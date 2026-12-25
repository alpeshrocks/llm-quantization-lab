"""Tests for behavioral cliff suite determinism and synthetic labeling."""

from __future__ import annotations

from llm_quant.cliff_suite import SCORING_MODE, build_frozen_suite, evaluate_cliff
from llm_quant.model_harness import TinyModelConfig, TinyOutlierLM


def test_frozen_suite_structure() -> None:
    suite = build_frozen_suite()
    assert len(suite) == 48
    tasks = {item.task for item in suite}
    assert tasks == {"json_schema", "tool_call", "needle", "arithmetic"}


def test_evaluate_cliff_is_deterministic_and_labeled_simulated() -> None:
    cfg = TinyModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, seed=19)
    model = TinyOutlierLM(cfg)
    r1 = evaluate_cliff(model, method="gptq", bits=4, group_size=32, seed=19)
    r2 = evaluate_cliff(model, method="gptq", bits=4, group_size=32, seed=19)
    assert r1 == r2
    assert r1.is_simulated is True
    assert r1.scoring_mode == SCORING_MODE
    assert r1.perplexity >= 1.0
    assert 0.0 <= r1.json_valid_rate <= 1.0
    assert 0.0 <= r1.tool_arg_exact_rate <= 1.0
    assert 0.0 <= r1.needle_recall <= 1.0
    assert 0.0 <= r1.arithmetic_exact_rate <= 1.0
