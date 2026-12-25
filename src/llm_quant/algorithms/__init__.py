"""Post-training quantization algorithms for LLMs."""

from __future__ import annotations

from llm_quant.algorithms.awq import AWQResult, awq_quantize
from llm_quant.algorithms.gptq import GPTQResult, gptq_quantize
from llm_quant.algorithms.quarot import (
    QuaRotResult,
    activation_kurtosis,
    fwht,
    hadamard_matrix,
    outlier_ratio,
    quarot_quantize,
)
from llm_quant.algorithms.rtn import (
    Granularity,
    QuantizedWeight,
    effective_bits_overhead,
    quantize_activation_rtn,
    quantize_rtn,
)
from llm_quant.algorithms.smoothquant import (
    SmoothQuantResult,
    apply_smooth_equivalence,
    compute_smooth_scales,
    smoothquant_quantize,
)

__all__ = [
    "AWQResult",
    "GPTQResult",
    "Granularity",
    "QuaRotResult",
    "QuantizedWeight",
    "SmoothQuantResult",
    "activation_kurtosis",
    "apply_smooth_equivalence",
    "awq_quantize",
    "compute_smooth_scales",
    "effective_bits_overhead",
    "fwht",
    "gptq_quantize",
    "hadamard_matrix",
    "outlier_ratio",
    "quantize_activation_rtn",
    "quantize_rtn",
    "quarot_quantize",
    "smoothquant_quantize",
]
