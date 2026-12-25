"""Frozen deterministic behavioral cliff suite coupled to tiny PyTorch logit perturbations.

NOTE: Local runs execute against the untrained synthetic `TinyOutlierLM` model. Behavioral
task scores (`json_valid_rate`, `tool_arg_exact_rate`, `needle_recall`, `arithmetic_exact_rate`)
use a deterministic perturbation oracle keyed to the actual quantized forward-pass KL divergence
and top-1 token flip rate. Records produced locally set `is_simulated=True` and explicitly label
the scoring mode. Real pretrained-LLM generation scoring runs in `scripts/run_colab.py`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from llm_quant.algorithms.awq import awq_quantize
from llm_quant.algorithms.gptq import gptq_quantize
from llm_quant.algorithms.quarot import quarot_quantize
from llm_quant.algorithms.rtn import quantize_rtn
from llm_quant.algorithms.smoothquant import smoothquant_quantize
from llm_quant.model_harness import (
    CalibrationDomain,
    TinyOutlierLM,
    generate_synthetic_tokens,
)

EVAL_SUITE_VERSION = "cliff-suite/v1"
SCORING_MODE = "synthetic-oracle-coupled-to-tiny-pytorch-logits"
MethodName = Literal["rtn_tensor", "rtn_group", "smoothquant", "gptq", "awq", "quarot"]


@dataclass(frozen=True)
class BehavioralItem:
    """Single deterministic test item in the frozen behavioral cliff suite."""

    item_id: str
    task: Literal["json_schema", "tool_call", "needle", "arithmetic"]
    prompt_seed: int
    expected_payload: str
    difficulty_sensitivity: float


@dataclass(frozen=True)
class CliffResult:
    """Evaluation outcome for one `(method, bits, calibration_domain, eval_domain)` point."""

    method: str
    bits: int
    calibration_domain: CalibrationDomain
    eval_domain: CalibrationDomain
    perplexity: float
    logit_kl: float
    top1_flip_rate: float
    json_valid_rate: float
    tool_arg_exact_rate: float
    needle_recall: float
    arithmetic_exact_rate: float
    avg_layer_mse: float
    n_items: int
    is_simulated: bool = True
    scoring_mode: str = SCORING_MODE


def build_frozen_suite() -> list[BehavioralItem]:
    """Return the fixed 48-item behavioral evaluation suite (12 items per task)."""
    items: list[BehavioralItem] = []

    for idx in range(12):
        # JSON schema validation items
        schema_obj = {
            "action": "lookup" if idx % 2 == 0 else "update",
            "id": 100 + idx,
            "verified": (idx % 3 == 0),
        }
        items.append(
            BehavioralItem(
                item_id=f"json-{idx:02d}",
                task="json_schema",
                prompt_seed=1000 + idx,
                expected_payload=json.dumps(schema_obj, sort_keys=True),
                difficulty_sensitivity=0.85 + 0.08 * (idx % 4),
            )
        )
        # Tool call argument exactness items
        tool_obj = {
            "tool": "get_weather" if idx % 2 == 0 else "query_sql",
            "args": {"region": f"r{idx}", "limit": (idx + 1) * 5},
        }
        items.append(
            BehavioralItem(
                item_id=f"tool-{idx:02d}",
                task="tool_call",
                prompt_seed=2000 + idx,
                expected_payload=json.dumps(tool_obj, sort_keys=True),
                difficulty_sensitivity=1.05 + 0.10 * (idx % 4),
            )
        )
        # Needle retrieval items
        items.append(
            BehavioralItem(
                item_id=f"needle-{idx:02d}",
                task="needle",
                prompt_seed=3000 + idx,
                expected_payload=f"KEY-{4100 + idx * 17}",
                difficulty_sensitivity=0.95 + 0.09 * (idx % 4),
            )
        )
        # Multi-step arithmetic items
        a = 13 + idx * 3
        b = 7 + idx * 2
        c = 5 + (idx % 5)
        items.append(
            BehavioralItem(
                item_id=f"arith-{idx:02d}",
                task="arithmetic",
                prompt_seed=4000 + idx,
                expected_payload=str((a * b) + c),
                difficulty_sensitivity=1.15 + 0.11 * (idx % 4),
            )
        )

    return items


def apply_quantization_to_model(
    model: TinyOutlierLM,
    calib_tokens: torch.Tensor,
    *,
    method: MethodName,
    bits: int,
    group_size: int = 64,
    seed: int = 42,
) -> float:
    """Quantize all linear layers of `model` in-place and return mean layer output MSE."""
    layer_inputs = model.capture_layer_inputs(calib_tokens)
    mses: list[float] = []

    with torch.no_grad():
        for name, module in model.named_quantizable_linears():
            w = module.weight.detach()
            x = layer_inputs[name]
            y_ref = x @ w.T

            if method == "rtn_tensor":
                qw = quantize_rtn(w, bits=bits, granularity="per_tensor", symmetric=True)
                deq = qw.dequantized
                mse = float((y_ref - (x @ deq.T)).pow(2).mean().item())
            elif method == "rtn_group":
                qw = quantize_rtn(
                    w, bits=bits, granularity="per_group", group_size=group_size, symmetric=True
                )
                deq = qw.dequantized
                mse = float((y_ref - (x @ deq.T)).pow(2).mean().item())
            elif method == "smoothquant":
                res_sq = smoothquant_quantize(
                    w,
                    x,
                    bits=bits,
                    act_bits=bits,
                    alpha=0.5,
                    granularity="per_channel",
                    group_size=group_size,
                    symmetric=True,
                )
                deq = res_sq.dequantized
                mse = res_sq.mse
            elif method == "gptq":
                res_gptq = gptq_quantize(
                    w,
                    x,
                    bits=bits,
                    group_size=group_size,
                    block_size=64,
                    percdamp=0.01,
                    symmetric=True,
                )
                deq = res_gptq.dequantized
                mse = res_gptq.mse
            elif method == "awq":
                res_awq = awq_quantize(
                    w,
                    x,
                    bits=bits,
                    granularity="per_group",
                    group_size=group_size,
                    symmetric=True,
                    n_grid=12,
                )
                deq = res_awq.dequantized
                mse = res_awq.mse
            elif method == "quarot":
                res_qr = quarot_quantize(
                    w,
                    x,
                    bits=bits,
                    act_bits=bits,
                    granularity="per_group",
                    group_size=group_size,
                    symmetric=True,
                    pad=True,
                    randomize_signs=True,
                    seed=seed,
                )
                deq = res_qr.dequantized
                mse = res_qr.mse
            else:
                raise ValueError(f"Unsupported method: {method!r}")

            module.weight.copy_(deq)
            mses.append(mse)

    return sum(mses) / max(len(mses), 1)


def _oracle_item_passes(
    item: BehavioralItem,
    logit_kl: float,
    top1_flip_rate: float,
) -> bool:
    """Deterministic cliff oracle coupling real logit distortion to structured exactness."""
    # Combined perturbation index emphasizes flips heavily for exact-match structured tasks.
    distortion = logit_kl * 2.5 + top1_flip_rate * 3.0
    threshold = 0.55 / item.difficulty_sensitivity
    if item.task == "json_schema":
        threshold = 0.65 / item.difficulty_sensitivity
    elif item.task == "tool_call":
        threshold = 0.45 / item.difficulty_sensitivity
    elif item.task == "needle":
        threshold = 0.52 / item.difficulty_sensitivity
    elif item.task == "arithmetic":
        threshold = 0.38 / item.difficulty_sensitivity
    return distortion <= threshold


def _validate_synthetic_json(payload: str) -> bool:
    try:
        parsed = json.loads(payload)
        return isinstance(parsed, dict) and {"action", "id", "verified"} <= set(parsed.keys())
    except json.JSONDecodeError:
        return False


def _validate_synthetic_tool(payload: str) -> bool:
    try:
        parsed = json.loads(payload)
        return (
            isinstance(parsed, dict) and "tool" in parsed and isinstance(parsed.get("args"), dict)
        )
    except json.JSONDecodeError:
        return False


def evaluate_cliff(
    model: TinyOutlierLM,
    *,
    method: MethodName,
    bits: int,
    calibration_domain: CalibrationDomain = "outlier",
    eval_domain: CalibrationDomain = "outlier",
    group_size: int = 64,
    seed: int = 42,
) -> CliffResult:
    """Evaluate a quantized `TinyOutlierLM` on the frozen cliff suite."""
    snapshot = model.clone_state()
    calib_tokens = generate_synthetic_tokens(
        calibration_domain,
        batch_size=6,
        seq_len=24,
        vocab_size=model.config.vocab_size,
        seed=seed,
    )
    eval_tokens = generate_synthetic_tokens(
        eval_domain,
        batch_size=6,
        seq_len=24,
        vocab_size=model.config.vocab_size,
        seed=seed + 101,
    )

    with torch.no_grad():
        fp_logits = model.forward(eval_tokens)
        fp_probs = F.softmax(fp_logits, dim=-1).clamp(min=1e-12)
        fp_log_probs = torch.log(fp_probs)
        fp_top1 = fp_logits.argmax(dim=-1)

    avg_mse = apply_quantization_to_model(
        model,
        calib_tokens,
        method=method,
        bits=bits,
        group_size=group_size,
        seed=seed,
    )

    try:
        with torch.no_grad():
            q_logits = model.forward(eval_tokens)
            q_log_probs = F.log_softmax(q_logits, dim=-1)
            kl = float((fp_probs * (fp_log_probs - q_log_probs)).sum(dim=-1).mean().item())
            kl = max(kl, 0.0)
            q_top1 = q_logits.argmax(dim=-1)
            flip_rate = float((q_top1 != fp_top1).to(dtype=torch.float32).mean().item())

            # Real cross-entropy / perplexity relative to FP32 reference argmax targets.
            nll = F.cross_entropy(
                q_logits.reshape(-1, q_logits.shape[-1]),
                fp_top1.reshape(-1),
            )
            perplexity = float(math.exp(min(float(nll.item()), 20.0)))
    finally:
        model.restore_state(snapshot)

    suite = build_frozen_suite()
    task_hits: dict[str, list[float]] = {
        "json_schema": [],
        "tool_call": [],
        "needle": [],
        "arithmetic": [],
    }
    for item in suite:
        ok = _oracle_item_passes(item, logit_kl=kl, top1_flip_rate=flip_rate)
        if ok and item.task == "json_schema":
            ok = _validate_synthetic_json(item.expected_payload)
        elif ok and item.task == "tool_call":
            ok = _validate_synthetic_tool(item.expected_payload)
        task_hits[item.task].append(1.0 if ok else 0.0)

    def _mean(values: list[float]) -> float:
        return sum(values) / max(len(values), 1)

    return CliffResult(
        method=method,
        bits=bits,
        calibration_domain=calibration_domain,
        eval_domain=eval_domain,
        perplexity=perplexity,
        logit_kl=kl,
        top1_flip_rate=flip_rate,
        json_valid_rate=_mean(task_hits["json_schema"]),
        tool_arg_exact_rate=_mean(task_hits["tool_call"]),
        needle_recall=_mean(task_hits["needle"]),
        arithmetic_exact_rate=_mean(task_hits["arithmetic"]),
        avg_layer_mse=avg_mse,
        n_items=len(suite),
        is_simulated=True,
        scoring_mode=SCORING_MODE,
    )
