"""Mathematical invariant tests for RTN, SmoothQuant, GPTQ, AWQ, and QuaRot."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm_quant.algorithms.awq import awq_quantize
from llm_quant.algorithms.gptq import gptq_quantize
from llm_quant.algorithms.quarot import (
    activation_kurtosis,
    fwht,
    hadamard_matrix,
    outlier_ratio,
    quarot_quantize,
)
from llm_quant.algorithms.rtn import (
    effective_bits_overhead,
    quantize_activation_rtn,
    quantize_rtn,
)
from llm_quant.algorithms.smoothquant import (
    apply_smooth_equivalence,
    compute_smooth_scales,
    smoothquant_quantize,
)
from llm_quant.model_harness import generate_outlier_matrix


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16, 32, 64])
def test_hadamard_orthogonality_and_fwht_match(n: int) -> None:
    H = hadamard_matrix(n, dtype=torch.float64)
    eye = torch.eye(n, dtype=torch.float64)
    assert torch.allclose(H @ H.T, eye, atol=1e-6)
    assert torch.allclose(H.T @ H, eye, atol=1e-6)

    gen = torch.Generator(device="cpu").manual_seed(123 + n)
    x = torch.randn((5, n), generator=gen, dtype=torch.float64)
    y_mat = x @ H.T
    y_fast = fwht(x, pad=False, normalize=True)
    assert torch.allclose(y_fast, y_mat, atol=1e-6)
    assert torch.allclose(fwht(y_fast, pad=False, normalize=True), x, atol=1e-6)


def test_fwht_padding_and_validation() -> None:
    gen = torch.Generator(device="cpu").manual_seed(9)
    x = torch.randn((3, 50), generator=gen, dtype=torch.float32)
    with pytest.raises(ValueError, match="power of 2"):
        fwht(x, pad=False)
    rotated = fwht(x, pad=True, normalize=True)
    assert rotated.shape == (3, 64)
    recovered = fwht(rotated, pad=False, normalize=True)[:, :50]
    assert torch.allclose(recovered, x, atol=1e-5)
    # Norm preservation holds under zero-padded orthogonal rotation.
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_smoothquant_pre_quant_functional_equivalence() -> None:
    w, x = generate_outlier_matrix(
        n_samples=64, out_features=64, in_features=64, outlier_scale=30.0, seed=11
    )
    scales = compute_smooth_scales(x, w, alpha=0.5)
    x_s, w_s = apply_smooth_equivalence(x, w, scales)
    assert torch.allclose(x_s @ w_s.T, x @ w.T, atol=1e-4, rtol=1e-4)


def test_algorithms_reduce_mse_vs_naive_per_tensor_rtn() -> None:
    w, x = generate_outlier_matrix(
        n_samples=256,
        out_features=128,
        in_features=128,
        outlier_channels=(3, 19, 47, 91),
        outlier_scale=25.0,
        seed=42,
    )
    y_ref = x @ w.T

    rtn_t = quantize_rtn(w, bits=4, granularity="per_tensor", symmetric=True)
    mse_rtn_t = float((y_ref - (x @ rtn_t.dequantized.T)).pow(2).mean().item())

    x_q_naive = quantize_activation_rtn(x, bits=4, granularity="per_tensor", symmetric=True)
    mse_rtn_wa = float((y_ref - (x_q_naive @ rtn_t.dequantized.T)).pow(2).mean().item())

    sq = smoothquant_quantize(
        w, x, bits=4, act_bits=4, alpha=0.5, granularity="per_channel", symmetric=True
    )
    gptq = gptq_quantize(w, x, bits=4, group_size=64, block_size=64, percdamp=0.01)
    awq = awq_quantize(w, x, bits=4, granularity="per_group", group_size=64, n_grid=20)
    qr = quarot_quantize(w, x, bits=4, act_bits=4, granularity="per_group", group_size=64, seed=42)

    assert gptq.mse < mse_rtn_t
    assert awq.mse < mse_rtn_t
    assert sq.mse < mse_rtn_wa
    assert qr.mse < mse_rtn_wa
    # SmoothQuant weight-only also improves vs naive per-tensor RTN.
    assert sq.weight_only_mse < mse_rtn_t


def test_quarot_reduces_activation_kurtosis_and_outlier_ratio() -> None:
    w, x = generate_outlier_matrix(
        n_samples=128,
        out_features=128,
        in_features=128,
        outlier_channels=(0, 31, 63),
        outlier_scale=40.0,
        seed=7,
    )
    kurt_before = activation_kurtosis(x)
    out_before = outlier_ratio(x)
    res = quarot_quantize(w, x, bits=4, act_bits=4, randomize_signs=True, seed=7)
    assert res.act_kurtosis_before == pytest.approx(kurt_before, rel=1e-5)
    assert res.outlier_ratio_before == pytest.approx(out_before, rel=1e-5)
    assert res.act_kurtosis_after < res.act_kurtosis_before * 0.25
    assert res.outlier_ratio_after < res.outlier_ratio_before * 0.6


def test_rtn_granularities_and_padding() -> None:
    gen = torch.Generator(device="cpu").manual_seed(5)
    w = torch.randn((17, 50), generator=gen, dtype=torch.float32)

    for gran in ("per_tensor", "per_channel", "per_group"):
        for sym in (True, False):
            res = quantize_rtn(w, bits=4, granularity=gran, group_size=16, symmetric=sym)
            assert res.dequantized.shape == w.shape
            assert res.qweight.shape == w.shape
            assert res.qweight.dtype == torch.int8
            assert torch.isfinite(res.dequantized).all()
            if sym:
                assert res.zeros is None
            else:
                assert res.zeros is not None

    assert effective_bits_overhead(4, 64, symmetric=True) == pytest.approx(4.25)
    assert effective_bits_overhead(4, 64, symmetric=False) == pytest.approx(4.5)


def test_gptq_actorder_and_asymmetric() -> None:
    w, x = generate_outlier_matrix(
        n_samples=128, out_features=64, in_features=64, outlier_scale=20.0, seed=13
    )
    res = gptq_quantize(w, x, bits=4, group_size=32, block_size=32, symmetric=False, actorder=True)
    assert res.dequantized.shape == w.shape
    assert res.zeros is not None
    assert torch.isfinite(res.dequantized).all()
    assert res.mse >= 0.0


@given(
    bits=st.sampled_from([2, 3, 4, 8]),
    symmetric=st.booleans(),
)
@settings(max_examples=8, deadline=None)
def test_rtn_monotonic_range_property(bits: int, symmetric: bool) -> None:
    gen = torch.Generator(device="cpu").manual_seed(101)
    w = torch.randn((16, 32), generator=gen, dtype=torch.float32)
    res = quantize_rtn(w, bits=bits, granularity="per_channel", symmetric=symmetric)
    assert res.qweight.dtype == torch.int8
    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        assert int(res.qweight.min().item()) >= -qmax
        assert int(res.qweight.max().item()) <= qmax
    elif bits == 8:
        assert int(res.qweight.min().item()) >= -128
        assert int(res.qweight.max().item()) <= 127
    else:
        assert int(res.qweight.min().item()) >= 0
        assert int(res.qweight.max().item()) <= (1 << bits) - 1
