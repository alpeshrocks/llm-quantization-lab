"""Round-to-nearest (RTN) quantization for weights and activations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

Granularity = Literal["per_tensor", "per_channel", "per_group"]


@dataclass(frozen=True)
class QuantizedWeight:
    """Result of quantizing and dequantizing a 2D weight matrix."""

    dequantized: torch.Tensor
    qweight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor | None
    bits: int
    group_size: int
    granularity: Granularity
    symmetric: bool


def _qbounds(bits: int, symmetric: bool) -> tuple[int, int]:
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be in [2, 8] for int8 storage, got {bits}")
    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        return -qmax, qmax
    if bits == 8:
        return -128, 127
    return 0, (1 << bits) - 1


def _quantize_along_last_dim(
    tensor: torch.Tensor,
    bits: int,
    symmetric: bool,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    qmin, qmax = _qbounds(bits, symmetric)
    t = tensor.to(dtype=torch.float32)

    if symmetric:
        max_abs = t.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
        scales = max_abs / float(qmax)
        q = torch.round(t / scales).clamp(qmin, qmax)
        deq = q * scales
        return deq, q.to(torch.int8), scales.squeeze(-1), None

    t_min = t.amin(dim=-1, keepdim=True)
    t_max = t.amax(dim=-1, keepdim=True)
    span = (t_max - t_min).clamp(min=eps)
    scales = span / float(qmax - qmin)
    zeros = torch.round(-t_min / scales + float(qmin)).clamp(qmin, qmax)
    q = torch.round(t / scales + zeros).clamp(qmin, qmax)
    deq = (q - zeros) * scales
    return deq, q.to(torch.int8), scales.squeeze(-1), zeros.squeeze(-1)


def quantize_rtn(
    weight: torch.Tensor,
    *,
    bits: int = 4,
    granularity: Granularity = "per_group",
    group_size: int = 64,
    symmetric: bool = True,
    eps: float = 1e-8,
) -> QuantizedWeight:
    """Quantize a 2D weight tensor `[out_features, in_features]` using RTN."""
    if weight.ndim != 2:
        raise ValueError(
            f"weight must be 2D [out_features, in_features], got {tuple(weight.shape)}"
        )
    out_features, in_features = weight.shape
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    w = weight.detach().to(dtype=torch.float32)

    if granularity == "per_tensor":
        deq_flat, q_flat, scale_1d, zero_1d = _quantize_along_last_dim(
            w.reshape(1, -1), bits=bits, symmetric=symmetric, eps=eps
        )
        return QuantizedWeight(
            dequantized=deq_flat.reshape(out_features, in_features),
            qweight=q_flat.reshape(out_features, in_features),
            scales=scale_1d,
            zeros=zero_1d,
            bits=bits,
            group_size=out_features * in_features,
            granularity=granularity,
            symmetric=symmetric,
        )

    if granularity == "per_channel":
        deq, q, scales, zeros = _quantize_along_last_dim(w, bits=bits, symmetric=symmetric, eps=eps)
        return QuantizedWeight(
            dequantized=deq,
            qweight=q,
            scales=scales,
            zeros=zeros,
            bits=bits,
            group_size=in_features,
            granularity=granularity,
            symmetric=symmetric,
        )

    if granularity == "per_group":
        effective_group = min(group_size, in_features)
        remainder = in_features % effective_group
        pad_cols = 0 if remainder == 0 else effective_group - remainder
        if pad_cols > 0:
            w_padded = torch.nn.functional.pad(w, (0, pad_cols), mode="constant", value=0.0)
        else:
            w_padded = w
        n_groups = w_padded.shape[1] // effective_group
        w_grouped = w_padded.reshape(out_features, n_groups, effective_group)
        deq_g, q_g, scales_g, zeros_g = _quantize_along_last_dim(
            w_grouped, bits=bits, symmetric=symmetric, eps=eps
        )
        deq = deq_g.reshape(out_features, n_groups * effective_group)[:, :in_features].contiguous()
        q = q_g.reshape(out_features, n_groups * effective_group)[:, :in_features].contiguous()
        return QuantizedWeight(
            dequantized=deq,
            qweight=q,
            scales=scales_g.contiguous(),
            zeros=zeros_g.contiguous() if zeros_g is not None else None,
            bits=bits,
            group_size=effective_group,
            granularity=granularity,
            symmetric=symmetric,
        )

    raise ValueError(f"Unsupported granularity: {granularity!r}")


def quantize_activation_rtn(
    activations: torch.Tensor,
    *,
    bits: int = 8,
    granularity: Literal["per_tensor", "per_token"] = "per_tensor",
    symmetric: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Simulate fake RTN quantization on activation tensor `[..., d_in]`."""
    x = activations.detach().to(dtype=torch.float32)
    orig_shape = x.shape
    if granularity == "per_tensor":
        deq, _, _, _ = _quantize_along_last_dim(
            x.reshape(1, -1), bits=bits, symmetric=symmetric, eps=eps
        )
        return deq.reshape(orig_shape)
    if granularity == "per_token":
        deq, _, _, _ = _quantize_along_last_dim(
            x.reshape(-1, orig_shape[-1]), bits=bits, symmetric=symmetric, eps=eps
        )
        return deq.reshape(orig_shape)
    raise ValueError(f"Unsupported activation granularity: {granularity!r}")


def effective_bits_overhead(
    bits: int,
    group_size: int,
    *,
    symmetric: bool = True,
    scale_bits: int = 16,
    zero_bits: int = 16,
) -> float:
    """Return effective bits per weight including group scale and zero-point metadata."""
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    meta_bits = scale_bits if symmetric else (scale_bits + zero_bits)
    return float(bits) + float(meta_bits) / float(group_size)
