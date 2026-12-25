# Design Notes

This document explains the mathematical choices, trade-offs, cross-repo contracts, and Colab Pro GPU evaluation plan behind `llm-quantization-lab`.

## Goals and Scope

`llm-quantization-lab` isolates post-training quantization (PTQ) algorithms from serving kernels so each method can be checked for exact mathematical invariants locally on CPU, then swept on pretrained checkpoints on a Colab Pro GPU.

1. Local CPU runs must be fast, deterministic, offline, and thread-capped (`OMP_NUM_THREADS=4`, `VECLIB_MAXIMUM_THREADS=4`).
2. Cross-repo outputs must adhere to two frozen contracts:
   - `inference-contract/v1` JSONL records (`src/llm_quant/contract.py`)
   - `quant-export/v1` weight export directories (`src/llm_quant/export.py`)
3. Synthetic measurements must never be presented as real pretrained-LLM accuracy.

## Mathematical Notes

### RTN (`algorithms/rtn.py`)
Uniform affine quantization maps a float range to integer grid `[qmin, qmax]`:
- Symmetric (`qmin = -qmax`, `qmax = 2^(b-1) - 1`): `s = max(|w|) / qmax`, `q = clip(round(w / s), qmin, qmax)`, `w_hat = q * s`.
- Asymmetric (`qmin = 0`, `qmax = 2^b - 1`): `s = (max(w) - min(w)) / qmax`, `z = clip(round(-min(w) / s), qmin, qmax)`, `w_hat = (q - z) * s`.

For per-group quantization with group size `g` and `k`-bit scale/zero metadata, effective bits per weight is `b + k / g` (symmetric FP16 scale) or `b + 2k / g` (asymmetric FP16 scale + zero).

### SmoothQuant (`algorithms/smoothquant.py`)
Activation tensors in transformers carry persistent outlier channels that dominate per-tensor activation scales. SmoothQuant migrates difficulty from activations `X` into weights `W` with a diagonal positive vector `s`:

```
s_j = max(|X_{:, j}|)^alpha / max(|W_{:, j}|)^(1 - alpha)
Y = X W^T = (X diag(s)^-1) (diag(s) W^T) = X_s W_s^T
```

The pre-quantization transform is algebraically exact. After scaling, both `X_s` and `W_s` have tighter dynamic ranges and quantize with lower W+A MSE.

### GPTQ (`algorithms/gptq.py`)
GPTQ solves the layer-wise quadratic reconstruction problem `min ||X W^T - X W_q^T||_F^2`. The Hessian is `H = (2 / n) X^T X`. With damping `lambda = percdamp * mean(diag(H))`, Cholesky inversion produces upper-triangular `H^{-1/2}`. Each column `j` is quantized and its scaled rounding error `(w_j - q_j) / [H^{-1}]_{jj}` is subtracted from remaining unquantized columns in blocks (`block_size`) to preserve output activations. Calculations run in `float64` to prevent Cholesky instability on high-kurtosis outlier channels.

### AWQ (`algorithms/awq.py`)
AWQ protects salient weight channels determined by activation mean magnitude `s_x = E[|X|]`. It searches `ratio in [0, 1]` on a uniform grid, forming `s = s_x^ratio / sqrt(max(s_x^ratio) * min(s_x^ratio))`, quantizing `W * s`, and selecting the ratio that minimizes output MSE `mean((X W^T - X (Q(W * s) / s)^T)^2)`. Because `ratio = 0.0` is included in the grid, output MSE is guaranteed `<=` baseline RTN.

### QuaRot (`algorithms/quarot.py`)
QuaRot multiplies both activations and weights by a randomized orthogonal Hadamard matrix `Q = D H`, where `D = diag(+-1)` and `H` is the normalized Walsh-Hadamard matrix (`H H^T = I`). In rotated coordinates, axis-aligned spikes are distributed uniformly across all dimensions, collapsing activation kurtosis toward the Gaussian baseline (~3.0) while leaving `X W^T` unchanged prior to quantization. Non-power-of-two input dimensions are either rejected (`pad=False`) or zero-padded to the next power of two (`pad=True`), which preserves exact L2 norms and inner products.

### Sensitivity and Mixed-Precision Allocation (`sensitivity.py`)
Each linear layer is profiled using diagonal Hessian trace `tr(H)`, output MSE, and single-layer logit KL divergence `KL(p_fp || p_q)` across candidate bit widths `(2, 3, 4, 8)`. The greedy allocator starts every layer at the minimum bit width and repeatedly upgrades the layer/bit transition maximizing `(loss_curr - loss_next) / (params * delta_bits)` without exceeding `target_avg_bits`.

## Alternatives Considered

- **Custom CUDA/Metal packed-int4 kernels**: Out of scope for this repo. Keeping fake-quantized `float32` reconstructions and `int8` integer grids lets `llm-quantization-lab` focus on algorithmic accuracy and export clean `quant-export/v1` artifacts consumed by serving/KV benchmarks.
- **Matplotlib for SVG generation**: Avoided to keep base dependencies minimal (`numpy`, `pydantic`, `torch`). `report.py` emits deterministic standalone SVG directly.
- **Learned Hessian/STE optimization (QuIP#/OmniQuant)**: Deferred; the five classical PTQ methods cover scaling, Hessian compensation, migration, and orthogonal rotation with predictable runtime and no backprop loop.
- **Hard dependency on HuggingFace `transformers`**: Avoided locally so the repo stays lightweight and offline-clean. Pretrained checkpoints are loaded only inside the `colab` optional extra (`scripts/run_colab.py`).

## Trade-offs and Limits

- `TinyOutlierLM` is an untrained deterministic transformer with injected outlier channels. It validates algorithm math, outlier dynamics, and cross-repo contracts, not real-world language modeling degradation.
- The local behavioral cliff suite couples real quantized PyTorch KL divergence and top-1 token flip rates to a deterministic synthetic oracle. True string-level JSON/tool/needle scoring requires a pretrained instruct model run via `scripts/run_colab.py`.
- GPTQ in `float64` is accurate and robust on lab-sized matrices but slower than GPU-fused Triton kernels on 7B+ layers.

## Colab Pro GPU Plan

Target ungated checkpoints:
- `Qwen/Qwen2.5-1.5B-Instruct` (L4 or A100)
- `Qwen/Qwen2.5-7B-Instruct` (A100 or 24GB L4)

Execute `notebooks/colab_quantization_lab.ipynb` or `scripts/run_colab.py` to generate real `inference-contract/v1` records in `results/colab/` (`is_simulated=false`), then run `llm-quant report` to integrate results.
