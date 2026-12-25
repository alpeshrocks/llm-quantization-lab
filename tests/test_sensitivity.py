"""Tests for per-layer sensitivity profiling and greedy mixed-precision allocation."""

from __future__ import annotations

import pytest

from llm_quant.model_harness import TinyModelConfig, TinyOutlierLM, generate_synthetic_tokens
from llm_quant.sensitivity import (
    LayerSensitivity,
    allocate_mixed_precision,
    profile_model_sensitivity,
)


def test_allocator_respects_target_bit_budget_and_prioritizes_sensitive_layers() -> None:
    layers = [
        LayerSensitivity(
            name="sensitive",
            param_count=1000,
            hessian_trace=50.0,
            mse_by_bits={2: 10.0, 3: 4.0, 4: 1.0, 8: 0.05},
            kl_by_bits={2: 5.0, 3: 2.0, 4: 0.5, 8: 0.02},
            weighted_err_by_bits={2: 20.0, 3: 8.0, 4: 2.0, 8: 0.1},
        ),
        LayerSensitivity(
            name="robust_a",
            param_count=1000,
            hessian_trace=1.0,
            mse_by_bits={2: 0.2, 3: 0.15, 4: 0.1, 8: 0.05},
            kl_by_bits={2: 0.1, 3: 0.08, 4: 0.05, 8: 0.02},
            weighted_err_by_bits={2: 0.4, 3: 0.3, 4: 0.2, 8: 0.1},
        ),
        LayerSensitivity(
            name="robust_b",
            param_count=1000,
            hessian_trace=1.0,
            mse_by_bits={2: 0.2, 3: 0.15, 4: 0.1, 8: 0.05},
            kl_by_bits={2: 0.1, 3: 0.08, 4: 0.05, 8: 0.02},
            weighted_err_by_bits={2: 0.4, 3: 0.3, 4: 0.2, 8: 0.1},
        ),
    ]
    plan = allocate_mixed_precision(layers, target_avg_bits=4.0, metric="kl")
    assert plan.achieved_avg_bits <= 4.0 + 1e-9
    assert plan.bits_by_layer["sensitive"] > plan.bits_by_layer["robust_a"]
    assert plan.bits_by_layer["sensitive"] > plan.bits_by_layer["robust_b"]
    assert plan.fp16_bits_saved_pct == pytest.approx((1.0 - plan.achieved_avg_bits / 16.0) * 100.0)


def test_allocator_rejects_infeasible_budget() -> None:
    layer = LayerSensitivity(
        name="l0",
        param_count=100,
        hessian_trace=1.0,
        mse_by_bits={2: 1.0, 4: 0.2},
        kl_by_bits={2: 1.0, 4: 0.2},
        weighted_err_by_bits={2: 1.0, 4: 0.2},
    )
    with pytest.raises(ValueError, match="below minimum"):
        allocate_mixed_precision([layer], target_avg_bits=1.5, metric="kl")


def test_profile_model_sensitivity_end_to_end() -> None:
    model = TinyOutlierLM(TinyModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, seed=3))
    tokens = generate_synthetic_tokens("outlier", batch_size=4, seq_len=16, seed=3)
    sens = profile_model_sensitivity(model, tokens, candidate_bits=(2, 4, 8), group_size=32)
    assert len(sens) == len(model.named_quantizable_linears())
    assert all(s.hessian_trace > 0.0 for s in sens)
    plan = allocate_mixed_precision(sens, target_avg_bits=3.5, metric="mse")
    assert plan.achieved_avg_bits <= 3.5 + 1e-9
