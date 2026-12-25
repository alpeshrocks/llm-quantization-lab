"""GPTQ layer-wise Cholesky Hessian compensation (Frantar et al., 2023)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GPTQResult:
    """Output of GPTQ quantization for a single linear layer."""

    dequantized: torch.Tensor
    qweight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor | None
    mse: float
    damp: float
    block_size: int
    group_size: int
    bits: int


def _compute_group_params(
    block_w: torch.Tensor,
    bits: int,
    symmetric: bool,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor | None, int, int]:
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        qmin = -qmax
        max_abs = block_w.abs().amax(dim=1, keepdim=True).clamp(min=eps)
        scales = max_abs / float(qmax)
        return scales, None, qmin, qmax

    qmin = -128 if bits == 8 else 0
    qmax = 127 if bits == 8 else (1 << bits) - 1
    w_min = block_w.amin(dim=1, keepdim=True)
    w_max = block_w.amax(dim=1, keepdim=True)
    scales = (w_max - w_min).clamp(min=eps) / float(qmax - qmin)
    zeros = torch.round(-w_min / scales + float(qmin)).clamp(qmin, qmax)
    return scales, zeros, qmin, qmax


def _cholesky_inverse(H: torch.Tensor, percdamp: float) -> tuple[torch.Tensor, float]:
    d = H.shape[0]
    diag = torch.diagonal(H)
    mean_diag = float(diag.mean().item())
    if mean_diag <= 0.0:
        mean_diag = 1.0
    damp = max(percdamp * mean_diag, 1e-8)
    eye = torch.eye(d, dtype=H.dtype, device=H.device)

    for _ in range(8):
        H_damped = H + damp * eye
        try:
            chol = torch.linalg.cholesky(H_damped)
            H_inv = torch.cholesky_inverse(chol)
            H_inv_chol = torch.linalg.cholesky(H_inv, upper=True)
            return H_inv_chol, damp
        except RuntimeError:
            damp *= 10.0

    raise RuntimeError("Failed to compute positive-definite Cholesky inverse for GPTQ Hessian")


def gptq_quantize(
    weight: torch.Tensor,
    activations: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 64,
    block_size: int = 128,
    percdamp: float = 0.01,
    symmetric: bool = True,
    actorder: bool = False,
) -> GPTQResult:
    """Quantize a linear layer weight `[out_features, in_features]` using GPTQ."""
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D, got {tuple(weight.shape)}")
    x_2d = activations.detach().to(dtype=torch.float64).reshape(-1, activations.shape[-1])
    if x_2d.shape[1] != weight.shape[1]:
        raise ValueError(
            f"activation dim {x_2d.shape[1]} does not match weight in_features {weight.shape[1]}"
        )
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    out_features, in_features = weight.shape
    w_orig = weight.detach().to(dtype=torch.float64)
    n_samples = max(x_2d.shape[0], 1)

    H = (2.0 / float(n_samples)) * (x_2d.T @ x_2d)
    dead = torch.diagonal(H) == 0.0
    if bool(dead.any()):
        H[dead, dead] = 1.0

    w_work = w_orig.clone()
    if bool(dead.any()):
        w_work[:, dead] = 0.0

    if actorder:
        perm = torch.argsort(torch.diagonal(H), descending=True)
        invperm = torch.argsort(perm)
        w_work = w_work[:, perm]
        H = H[perm][:, perm]
    else:
        perm = None
        invperm = None

    H_inv_chol, damp = _cholesky_inverse(H, percdamp=percdamp)

    effective_group = min(group_size, in_features)
    n_groups = (in_features + effective_group - 1) // effective_group
    scales_out = torch.empty((out_features, n_groups), dtype=torch.float64, device=w_work.device)
    zeros_out = (
        None
        if symmetric
        else torch.empty((out_features, n_groups), dtype=torch.float64, device=w_work.device)
    )
    q_work = torch.empty((out_features, in_features), dtype=torch.int8, device=w_work.device)
    deq_work = torch.zeros_like(w_work)

    current_group = -1
    cur_scale = torch.ones((out_features, 1), dtype=torch.float64, device=w_work.device)
    cur_zero: torch.Tensor | None = None
    qmin = -((1 << (bits - 1)) - 1) if symmetric else (-128 if bits == 8 else 0)
    qmax = (1 << (bits - 1)) - 1 if symmetric else (127 if bits == 8 else (1 << bits) - 1)

    for col_start in range(0, in_features, block_size):
        col_end = min(col_start + block_size, in_features)
        count = col_end - col_start
        w_block = w_work[:, col_start:col_end].clone()
        q_block = torch.zeros_like(w_block)
        err_block = torch.zeros_like(w_block)
        hinv_block = H_inv_chol[col_start:col_end, col_start:col_end]

        for offset in range(count):
            col = col_start + offset
            g_idx = col // effective_group
            if g_idx != current_group:
                g_start = g_idx * effective_group
                g_end = min(g_start + effective_group, in_features)
                g_slice = (
                    w_block[:, offset : offset + (g_end - col)]
                    if g_start == col and g_end <= col_end
                    else w_work[:, g_start:g_end]
                )
                cur_scale, cur_zero, qmin, qmax = _compute_group_params(
                    g_slice, bits=bits, symmetric=symmetric
                )
                scales_out[:, g_idx] = cur_scale.squeeze(1)
                if zeros_out is not None and cur_zero is not None:
                    zeros_out[:, g_idx] = cur_zero.squeeze(1)
                current_group = g_idx

            w_col = w_block[:, offset : offset + 1]
            if symmetric or cur_zero is None:
                q_int = torch.round(w_col / cur_scale).clamp(qmin, qmax)
                q_deq = q_int * cur_scale
            else:
                q_int = torch.round(w_col / cur_scale + cur_zero).clamp(qmin, qmax)
                q_deq = (q_int - cur_zero) * cur_scale

            q_block[:, offset] = q_deq.squeeze(1)
            q_work[:, col] = q_int.squeeze(1).to(torch.int8)

            d = hinv_block[offset, offset]
            err = (w_col - q_deq) / d
            err_block[:, offset] = err.squeeze(1)

            if offset + 1 < count:
                w_block[:, offset + 1 :] -= err @ hinv_block[offset : offset + 1, offset + 1 :]

        deq_work[:, col_start:col_end] = q_block
        if col_end < in_features:
            w_work[:, col_end:] -= err_block @ H_inv_chol[col_start:col_end, col_end:]

    if perm is not None and invperm is not None:
        deq_final = deq_work[:, invperm]
        q_final = q_work[:, invperm]
    else:
        deq_final = deq_work
        q_final = q_work

    y_ref = x_2d @ w_orig.T
    y_q = x_2d @ deq_final.T
    mse = float((y_ref - y_q).pow(2).mean().item())

    return GPTQResult(
        dequantized=deq_final.to(dtype=torch.float32).contiguous(),
        qweight=q_final.contiguous(),
        scales=scales_out.to(dtype=torch.float32).contiguous(),
        zeros=zeros_out.to(dtype=torch.float32).contiguous() if zeros_out is not None else None,
        mse=mse,
        damp=damp,
        block_size=block_size,
        group_size=effective_group,
        bits=bits,
    )
