"""SmoothQuant activation/weight outlier migration (Xiao et al., 2023)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from llm_quant.algorithms.rtn import Granularity, quantize_activation_rtn, quantize_rtn


@dataclass(frozen=True)
class SmoothQuantResult:
    """Output of SmoothQuant quantization for a single linear layer."""

    dequantized: torch.Tensor
    qweight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor | None
    smooth_scales: torch.Tensor
    alpha: float
    mse: float
    weight_only_mse: float
    act_bits: int | None
    weight_bits: int


def compute_smooth_scales(
    activations: torch.Tensor,
    weight: torch.Tensor,
    *,
    alpha: float = 0.5,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compute per-channel migration scales `s = max(|X|)^alpha / max(|W|)^(1-alpha)`."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D, got {tuple(weight.shape)}")
    x_2d = activations.detach().to(dtype=torch.float32).reshape(-1, activations.shape[-1])
    if x_2d.shape[1] != weight.shape[1]:
        raise ValueError(
            f"activation dim {x_2d.shape[1]} does not match weight in_features {weight.shape[1]}"
        )
    w = weight.detach().to(dtype=torch.float32)
    act_max = x_2d.abs().amax(dim=0).clamp(min=eps)
    w_max = w.abs().amax(dim=0).clamp(min=eps)
    scales = act_max.pow(alpha) / w_max.pow(1.0 - alpha)
    return scales.clamp(min=eps)


def apply_smooth_equivalence(
    activations: torch.Tensor,
    weight: torch.Tensor,
    smooth_scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(X / s, W * s)` satisfying exact equivalence `(X / s) @ (W * s).T == X @ W.T`."""
    if smooth_scales.ndim != 1 or smooth_scales.shape[0] != weight.shape[1]:
        raise ValueError(
            f"smooth_scales shape {tuple(smooth_scales.shape)} must match "
            f"in_features ({weight.shape[1]},)"
        )
    s = smooth_scales.to(dtype=weight.dtype, device=weight.device)
    x_smooth = activations / s
    w_smooth = weight * s.unsqueeze(0)
    return x_smooth, w_smooth


def smoothquant_quantize(
    weight: torch.Tensor,
    activations: torch.Tensor,
    *,
    bits: int = 8,
    act_bits: int | None = None,
    alpha: float = 0.5,
    granularity: Granularity = "per_channel",
    group_size: int = 64,
    symmetric: bool = True,
    eps: float = 1e-5,
) -> SmoothQuantResult:
    """Apply SmoothQuant migration and quantize the smoothed weight (and optionally activations).

    `dequantized` holds the effective un-smoothed weight `dequant(W * s) / s` so callers
    can evaluate `X @ dequantized.T` directly or pair `qweight`/`scales` with `smooth_scales`.
    When `act_bits` is provided, `mse` measures joint W+A quantization error
    `mean((X @ W.T - Q(X / s) @ Q(W * s).T)^2)`. Otherwise `mse == weight_only_mse`.
    """
    w = weight.detach().to(dtype=torch.float32)
    x = activations.detach().to(dtype=torch.float32).reshape(-1, activations.shape[-1])
    y_ref = x @ w.T

    smooth_scales = compute_smooth_scales(x, w, alpha=alpha, eps=eps)
    x_smooth, w_smooth = apply_smooth_equivalence(x, w, smooth_scales)

    qw = quantize_rtn(
        w_smooth,
        bits=bits,
        granularity=granularity,
        group_size=group_size,
        symmetric=symmetric,
    )
    effective_deq = qw.dequantized / smooth_scales.unsqueeze(0)
    y_wo = x @ effective_deq.T
    weight_only_mse = float((y_ref - y_wo).pow(2).mean().item())

    if act_bits is not None:
        x_q = quantize_activation_rtn(
            x_smooth,
            bits=act_bits,
            granularity="per_tensor",
            symmetric=symmetric,
        )
        y_wa = x_q @ qw.dequantized.T
        mse = float((y_ref - y_wa).pow(2).mean().item())
    else:
        mse = weight_only_mse

    return SmoothQuantResult(
        dequantized=effective_deq,
        qweight=qw.qweight,
        scales=qw.scales,
        zeros=qw.zeros,
        smooth_scales=smooth_scales,
        alpha=alpha,
        mse=mse,
        weight_only_mse=weight_only_mse,
        act_bits=act_bits,
        weight_bits=bits,
    )
