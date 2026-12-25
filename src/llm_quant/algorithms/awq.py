"""AWQ activation-aware salient channel scaling (Lin et al., 2024)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from llm_quant.algorithms.rtn import Granularity, quantize_rtn


@dataclass(frozen=True)
class AWQResult:
    """Output of AWQ salient-channel scaling quantization for a single linear layer."""

    dequantized: torch.Tensor
    qweight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor | None
    smooth_scales: torch.Tensor
    best_ratio: float
    mse: float
    bits: int
    group_size: int


def awq_quantize(
    weight: torch.Tensor,
    activations: torch.Tensor,
    *,
    bits: int = 4,
    granularity: Granularity = "per_group",
    group_size: int = 64,
    symmetric: bool = True,
    n_grid: int = 20,
    eps: float = 1e-6,
) -> AWQResult:
    """Search salient channel scaling exponent `ratio in [0, 1]` minimizing output MSE."""
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D, got {tuple(weight.shape)}")
    if n_grid < 1:
        raise ValueError(f"n_grid must be >= 1, got {n_grid}")

    w = weight.detach().to(dtype=torch.float32)
    x = activations.detach().to(dtype=torch.float32).reshape(-1, activations.shape[-1])
    if x.shape[1] != w.shape[1]:
        raise ValueError(
            f"activation dim {x.shape[1]} does not match weight in_features {w.shape[1]}"
        )

    y_ref = x @ w.T
    x_mag = x.abs().mean(dim=0).clamp(min=eps)

    best_mse = float("inf")
    best_ratio = 0.0
    best_scales = torch.ones(w.shape[1], dtype=torch.float32, device=w.device)
    best_qw = quantize_rtn(
        w, bits=bits, granularity=granularity, group_size=group_size, symmetric=symmetric
    )

    for step in range(n_grid + 1):
        ratio = float(step) / float(n_grid)
        raw_scales = x_mag.pow(ratio).clamp(min=eps)
        norm_factor = torch.sqrt(raw_scales.amax() * raw_scales.amin()).clamp(min=eps)
        cand_scales = raw_scales / norm_factor

        w_scaled = w * cand_scales.unsqueeze(0)
        qw = quantize_rtn(
            w_scaled,
            bits=bits,
            granularity=granularity,
            group_size=group_size,
            symmetric=symmetric,
        )
        effective_deq = qw.dequantized / cand_scales.unsqueeze(0)
        y_q = x @ effective_deq.T
        mse = float((y_ref - y_q).pow(2).mean().item())

        if mse < best_mse:
            best_mse = mse
            best_ratio = ratio
            best_scales = cand_scales
            best_qw = qw

    best_deq = best_qw.dequantized / best_scales.unsqueeze(0)
    return AWQResult(
        dequantized=best_deq.contiguous(),
        qweight=best_qw.qweight.contiguous(),
        scales=best_qw.scales.contiguous(),
        zeros=best_qw.zeros.contiguous() if best_qw.zeros is not None else None,
        smooth_scales=best_scales.contiguous(),
        best_ratio=best_ratio,
        mse=best_mse,
        bits=bits,
        group_size=best_qw.group_size,
    )
