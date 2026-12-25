"""QuaRot fast Walsh-Hadamard orthogonal rotation (Ashkboos et al., 2024)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from llm_quant.algorithms.rtn import Granularity, quantize_activation_rtn, quantize_rtn


@dataclass(frozen=True)
class QuaRotResult:
    """Output of QuaRot rotated quantization for a single linear layer."""

    dequantized: torch.Tensor
    qweight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor | None
    signs: torch.Tensor | None
    padded_dim: int
    original_dim: int
    mse: float
    act_kurtosis_before: float
    act_kurtosis_after: float
    outlier_ratio_before: float
    outlier_ratio_after: float
    bits: int


def is_power_of_two(n: int) -> bool:
    """Return True if `n` is a positive power of two."""
    return n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    """Return the smallest power of two >= `n`."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    return 1 << (n - 1).bit_length()


def hadamard_matrix(n: int, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Construct the normalized orthogonal Hadamard matrix of order `n` (power of 2)."""
    if not is_power_of_two(n):
        raise ValueError(f"Hadamard order must be a power of 2, got {n}")
    h = torch.tensor([[1.0]], dtype=dtype)
    while h.shape[0] < n:
        top = torch.cat([h, h], dim=1)
        bottom = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bottom], dim=0)
    return h / math.sqrt(float(n))


def fwht(
    x: torch.Tensor,
    *,
    pad: bool = False,
    normalize: bool = True,
) -> torch.Tensor:
    """Apply the Fast Walsh-Hadamard Transform along the last dimension."""
    if x.ndim < 1:
        raise ValueError("Input tensor must have at least 1 dimension")
    dim = x.shape[-1]
    if not is_power_of_two(dim):
        if not pad:
            raise ValueError(
                f"Last dimension {dim} is not a power of 2; pass pad=True to zero-pad cleanly"
            )
        target_dim = next_power_of_two(dim)
        out = torch.nn.functional.pad(x, (0, target_dim - dim), mode="constant", value=0.0)
    else:
        target_dim = dim
        out = x.clone()

    orig_shape = out.shape
    y = out.reshape(-1, target_dim)
    h = 1
    while h < target_dim:
        y = y.reshape(-1, 2, h)
        a = y[:, 0, :]
        b = y[:, 1, :]
        y = torch.stack([a + b, a - b], dim=1).reshape(-1, target_dim)
        h *= 2

    if normalize:
        y = y / math.sqrt(float(target_dim))
    return y.reshape(orig_shape)


def activation_kurtosis(x: torch.Tensor, eps: float = 1e-8) -> float:
    """Compute excess-free fourth-moment kurtosis across the last dimension (mean over rows)."""
    x_2d = x.detach().to(dtype=torch.float64).reshape(-1, x.shape[-1])
    mean = x_2d.mean(dim=-1, keepdim=True)
    centered = x_2d - mean
    var = centered.pow(2).mean(dim=-1).clamp(min=eps * eps)
    m4 = centered.pow(4).mean(dim=-1)
    kurt = m4 / var.pow(2)
    return float(kurt.mean().item())


def outlier_ratio(x: torch.Tensor, eps: float = 1e-8) -> float:
    """Compute mean `max(|x_i|) / rms(x)` across rows."""
    x_2d = x.detach().to(dtype=torch.float64).reshape(-1, x.shape[-1])
    max_abs = x_2d.abs().amax(dim=-1)
    rms = torch.sqrt(x_2d.pow(2).mean(dim=-1).clamp(min=eps * eps))
    return float((max_abs / rms).mean().item())


def _random_signs(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int64)
    signs = bits.to(dtype=torch.float32) * 2.0 - 1.0
    return signs.to(device=device)


def quarot_quantize(
    weight: torch.Tensor,
    activations: torch.Tensor,
    *,
    bits: int = 4,
    act_bits: int | None = None,
    granularity: Granularity = "per_group",
    group_size: int = 64,
    symmetric: bool = True,
    pad: bool = True,
    randomize_signs: bool = True,
    seed: int = 42,
) -> QuaRotResult:
    """Rotate activations and weights with a Hadamard transform before quantization.

    Since `H` (with optional diagonal sign matrix `D`) is orthogonal,
    `(X D H) @ (W D H).T == X @ W.T` before quantization.
    Rotation spreads axis-aligned outliers evenly across all channels.
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D, got {tuple(weight.shape)}")
    w = weight.detach().to(dtype=torch.float32)
    x = activations.detach().to(dtype=torch.float32).reshape(-1, activations.shape[-1])
    if x.shape[1] != w.shape[1]:
        raise ValueError(
            f"activation dim {x.shape[1]} does not match weight in_features {w.shape[1]}"
        )

    orig_dim = w.shape[1]
    if not is_power_of_two(orig_dim) and not pad:
        raise ValueError(f"in_features {orig_dim} must be a power of 2 when pad=False")
    padded_dim = orig_dim if is_power_of_two(orig_dim) else next_power_of_two(orig_dim)

    kurt_before = activation_kurtosis(x)
    out_before = outlier_ratio(x)

    signs: torch.Tensor | None = None
    if randomize_signs:
        signs = _random_signs(orig_dim, seed=seed, device=w.device)
        x_in = x * signs.unsqueeze(0)
        w_in = w * signs.unsqueeze(0)
    else:
        x_in = x
        w_in = w

    x_rot = fwht(x_in, pad=pad, normalize=True)
    w_rot = fwht(w_in, pad=pad, normalize=True)

    kurt_after = activation_kurtosis(x_rot)
    out_after = outlier_ratio(x_rot)

    qw = quantize_rtn(
        w_rot,
        bits=bits,
        granularity=granularity,
        group_size=group_size,
        symmetric=symmetric,
    )

    y_ref = x @ w.T
    if act_bits is not None:
        x_rot_q = quantize_activation_rtn(
            x_rot,
            bits=act_bits,
            granularity="per_tensor",
            symmetric=symmetric,
        )
        y_q = x_rot_q @ qw.dequantized.T
    else:
        y_q = x_rot @ qw.dequantized.T
    mse = float((y_ref - y_q).pow(2).mean().item())

    # Map dequantized weight back to the original unrotated basis for drop-in X @ W.T eval.
    w_back = fwht(qw.dequantized, pad=False, normalize=True)[:, :orig_dim]
    if signs is not None:
        w_back = w_back * signs.unsqueeze(0)

    return QuaRotResult(
        dequantized=w_back.contiguous(),
        qweight=qw.qweight.contiguous(),
        scales=qw.scales.contiguous(),
        zeros=qw.zeros.contiguous() if qw.zeros is not None else None,
        signs=signs,
        padded_dim=padded_dim,
        original_dim=orig_dim,
        mse=mse,
        act_kurtosis_before=kurt_before,
        act_kurtosis_after=kurt_after,
        outlier_ratio_before=out_before,
        outlier_ratio_after=out_after,
        bits=bits,
    )
