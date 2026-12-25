"""Per-layer quantization sensitivity profiling and mixed-precision bit allocation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from llm_quant.algorithms.rtn import quantize_rtn
from llm_quant.model_harness import TinyOutlierLM


@dataclass(frozen=True)
class LayerSensitivity:
    """Measured per-layer distortion metrics across candidate bit widths."""

    name: str
    param_count: int
    hessian_trace: float
    mse_by_bits: dict[int, float]
    kl_by_bits: dict[int, float]
    weighted_err_by_bits: dict[int, float]


@dataclass(frozen=True)
class AllocationPlan:
    """Result of greedy fixed-average-bit-budget mixed-precision allocation."""

    target_avg_bits: float
    achieved_avg_bits: float
    fp16_bits_saved_pct: float
    total_params: int
    estimated_total_loss: float
    bits_by_layer: dict[str, int]
    metric: str


def profile_model_sensitivity(
    model: TinyOutlierLM,
    input_ids: torch.Tensor,
    *,
    candidate_bits: Sequence[int] = (2, 3, 4, 8),
    group_size: int = 64,
    symmetric: bool = True,
) -> list[LayerSensitivity]:
    """Profile each linear layer by Hessian trace, output MSE, and logit KL divergence."""
    if not candidate_bits:
        raise ValueError("candidate_bits must not be empty")
    sorted_bits = tuple(sorted(set(candidate_bits)))

    snapshot = model.clone_state()
    layer_inputs = model.capture_layer_inputs(input_ids)

    with torch.no_grad():
        fp_logits = model.forward(input_ids)
        fp_probs = F.softmax(fp_logits, dim=-1).clamp(min=1e-12)
        fp_log_probs = torch.log(fp_probs)

    results: list[LayerSensitivity] = []
    for name, module in model.named_quantizable_linears():
        w_orig = module.weight.detach().clone()
        x = layer_inputs[name]
        # Diagonal Hessian approximation: diag(H) = (2 / n) * sum(x^2, dim=0)
        h_diag = (2.0 / float(max(x.shape[0], 1))) * x.pow(2).sum(dim=0)
        hessian_trace = float(h_diag.sum().item())
        y_ref = x @ w_orig.T

        mse_map: dict[int, float] = {}
        kl_map: dict[int, float] = {}
        werr_map: dict[int, float] = {}

        for bits in sorted_bits:
            qw = quantize_rtn(
                w_orig,
                bits=bits,
                granularity="per_group",
                group_size=group_size,
                symmetric=symmetric,
            )
            y_q = x @ qw.dequantized.T
            mse_map[bits] = float((y_ref - y_q).pow(2).mean().item())
            delta_sq = (w_orig - qw.dequantized).pow(2)
            werr_map[bits] = float((delta_sq * h_diag.unsqueeze(0)).mean().item())

            with torch.no_grad():
                module.weight.copy_(qw.dequantized)
                q_logits = model.forward(input_ids)
                q_log_probs = F.log_softmax(q_logits, dim=-1)
                kl = (fp_probs * (fp_log_probs - q_log_probs)).sum(dim=-1).mean()
                kl_map[bits] = max(float(kl.item()), 0.0)
                module.weight.copy_(w_orig)

        results.append(
            LayerSensitivity(
                name=name,
                param_count=int(w_orig.numel()),
                hessian_trace=hessian_trace,
                mse_by_bits=mse_map,
                kl_by_bits=kl_map,
                weighted_err_by_bits=werr_map,
            )
        )

    model.restore_state(snapshot)
    return results


def allocate_mixed_precision(
    layers: Sequence[LayerSensitivity],
    *,
    target_avg_bits: float = 4.0,
    candidate_bits: Sequence[int] | None = None,
    metric: str = "kl",
) -> AllocationPlan:
    """Greedily allocate per-layer bit widths under a strict average-bit budget.

    Starts every layer at the lowest candidate bit-width and repeatedly upgrades
    the layer offering the largest distortion reduction per extra bit spent.
    """
    if not layers:
        raise ValueError("layers must not be empty")
    if metric not in ("kl", "mse", "hessian"):
        raise ValueError(f"Unsupported metric {metric!r}; choose from 'kl', 'mse', 'hessian'")

    if candidate_bits is None:
        common = set(layers[0].kl_by_bits.keys())
        for layer in layers[1:]:
            common &= set(layer.kl_by_bits.keys())
        bits_list = sorted(common)
    else:
        bits_list = sorted(set(candidate_bits))

    if not bits_list:
        raise ValueError("No candidate bit widths available")

    min_bits = bits_list[0]
    if target_avg_bits < float(min_bits) - 1e-9:
        raise ValueError(
            f"target_avg_bits ({target_avg_bits}) is below minimum candidate bit width ({min_bits})"
        )

    def _loss(layer: LayerSensitivity, b: int) -> float:
        if metric == "kl":
            return layer.kl_by_bits[b]
        if metric == "mse":
            return layer.mse_by_bits[b]
        return layer.weighted_err_by_bits[b]

    total_params = sum(layer.param_count for layer in layers)
    total_bit_budget = target_avg_bits * float(total_params)
    assigned: dict[str, int] = {layer.name: min_bits for layer in layers}
    used_bits = float(min_bits * total_params)

    while True:
        best_gain = -1.0
        best_layer: LayerSensitivity | None = None
        best_next_bits = min_bits
        best_cost = 0.0

        for layer in layers:
            cur_b = assigned[layer.name]
            idx = bits_list.index(cur_b)
            if idx + 1 >= len(bits_list):
                continue
            for next_b in bits_list[idx + 1 :]:
                extra_bits = float(layer.param_count * (next_b - cur_b))
                if used_bits + extra_bits > total_bit_budget + 1e-9:
                    continue
                reduction = _loss(layer, cur_b) - _loss(layer, next_b)
                efficiency = reduction / max(extra_bits, 1.0)
                if efficiency > best_gain:
                    best_gain = efficiency
                    best_layer = layer
                    best_next_bits = next_b
                    best_cost = extra_bits

        if best_layer is None:
            break

        assigned[best_layer.name] = best_next_bits
        used_bits += best_cost

    achieved = used_bits / float(total_params)
    est_loss = sum(_loss(layer, assigned[layer.name]) for layer in layers)
    savings_pct = (1.0 - achieved / 16.0) * 100.0

    return AllocationPlan(
        target_avg_bits=float(target_avg_bits),
        achieved_avg_bits=achieved,
        fp16_bits_saved_pct=savings_pct,
        total_params=total_params,
        estimated_total_loss=est_loss,
        bits_by_layer=assigned,
        metric=metric,
    )
