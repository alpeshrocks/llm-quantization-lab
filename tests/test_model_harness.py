"""Tests for `TinyOutlierLM` harness and synthetic generators."""

from __future__ import annotations

import pytest
import torch

from llm_quant.algorithms.quarot import activation_kurtosis
from llm_quant.model_harness import (
    LinearLayerProvider,
    TinyModelConfig,
    TinyOutlierLM,
    generate_outlier_matrix,
    generate_synthetic_tokens,
)


def test_tiny_outlier_lm_protocol_and_outliers() -> None:
    cfg = TinyModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        outlier_channels=(2, 17),
        outlier_scale=20.0,
        seed=12,
    )
    model = TinyOutlierLM(cfg)
    assert isinstance(model, LinearLayerProvider)
    tokens = generate_synthetic_tokens("outlier", batch_size=3, seq_len=16, seed=12)
    logits = model(tokens)
    assert logits.shape == (3, 16, cfg.vocab_size)

    captured = model.capture_layer_inputs(tokens)
    first_attn = captured["blocks.0.attn.q_proj"]
    assert activation_kurtosis(first_attn) > 5.0


def test_state_snapshot_and_restore() -> None:
    model = TinyOutlierLM(TinyModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64))
    snap = model.clone_state()
    with torch.no_grad():
        for _, lin in model.named_quantizable_linears():
            lin.weight.zero_()
    model.restore_state(snap)
    for name, param in model.named_parameters():
        assert torch.equal(param, snap[name])


def test_generate_outlier_matrix_determinism() -> None:
    w1, x1 = generate_outlier_matrix(seed=99)
    w2, x2 = generate_outlier_matrix(seed=99)
    assert torch.equal(w1, w2)
    assert torch.equal(x1, x2)
    with pytest.raises(ValueError, match="Unknown calibration domain"):
        generate_synthetic_tokens("unknown")  # type: ignore[arg-type]
