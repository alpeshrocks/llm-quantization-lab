# Experiment Results

Hardware snapshot: `Apple M3` (16.0 GB RAM, device=`simulated`, simulated=`True`).

### Local Synthetic Benchmark (`TinyOutlierLM` / Outlier Matrix)

All numbers below are measured locally on CPU using deterministic synthetic matrices and the untrained `TinyOutlierLM` model (`is_simulated=true`). They verify algorithmic math and relative error trends, not pretrained LLM quality.

| Method | Bits | Granularity | Eff. bpw | Output MSE | W+A Mode | Source |
| --- | ---: | --- | ---: | ---: | --- | --- |
| `rtn_tensor` | 3 | per_tensor | 3.00 | 3.382178 | W-only | synthetic |
| `rtn_tensor_wa` | 3 | per_tensor | 3.00 | 6.471920 | W+A | synthetic |
| `rtn_group64` | 3 | per_group | 3.25 | 1.192728 | W-only | synthetic |
| `smoothquant` | 3 | per_channel | 3.12 | 3.174491 | W+A | synthetic |
| `gptq` | 3 | per_group | 3.25 | 0.937465 | W-only | synthetic |
| `awq` | 3 | per_group | 3.25 | 0.378206 | W-only | synthetic |
| `quarot` | 3 | per_group | 3.25 | 3.692306 | W+A | synthetic |
| `rtn_tensor` | 4 | per_tensor | 4.00 | 0.579845 | W-only | synthetic |
| `rtn_tensor_wa` | 4 | per_tensor | 4.00 | 1.933109 | W+A | synthetic |
| `rtn_group64` | 4 | per_group | 4.25 | 0.224077 | W-only | synthetic |
| `smoothquant` | 4 | per_channel | 4.12 | 0.894382 | W+A | synthetic |
| `gptq` | 4 | per_group | 4.25 | 0.157821 | W-only | synthetic |
| `awq` | 4 | per_group | 4.25 | 0.070201 | W-only | synthetic |
| `quarot` | 4 | per_group | 4.25 | 0.713228 | W+A | synthetic |
| `rtn_tensor` | 8 | per_tensor | 8.00 | 0.001835 | W-only | synthetic |
| `rtn_tensor_wa` | 8 | per_tensor | 8.00 | 0.035659 | W+A | synthetic |
| `rtn_group64` | 8 | per_group | 8.25 | 0.000686 | W-only | synthetic |
| `smoothquant` | 8 | per_channel | 8.12 | 0.002695 | W+A | synthetic |
| `gptq` | 8 | per_group | 8.25 | 0.000458 | W-only | synthetic |
| `awq` | 8 | per_group | 8.25 | 0.000231 | W-only | synthetic |
| `quarot` | 8 | per_group | 8.25 | 0.002108 | W+A | synthetic |

### Behavioral Cliff & Calibration Mismatch (Synthetic Oracle)

Perplexity, KL divergence, and top-1 flip rate come from actual quantized PyTorch forward passes on `TinyOutlierLM`. Task pass rates use a deterministic synthetic oracle coupled to those logit perturbations (`results/cliff.jsonl`).

| Method | Bits | Calib | Eval | PPL | KL | Top-1 Flip | JSON | Tool | Needle | Arith |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rtn_tensor` | 2 | outlier | outlier | 288.512 | 0.7024 | 0.993 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rtn_tensor` | 3 | outlier | outlier | 132.816 | 0.7304 | 0.958 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rtn_tensor` | 4 | outlier | outlier | 40.925 | 0.2464 | 0.688 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rtn_tensor` | 4 | prose | code_tool | 52.134 | 0.2823 | 0.792 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rtn_tensor` | 4 | code_tool | code_tool | 52.134 | 0.2823 | 0.792 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rtn_tensor` | 8 | outlier | outlier | 22.141 | 0.0041 | 0.049 | 1.00 | 1.00 | 1.00 | 1.00 |
| `rtn_group` | 2 | outlier | outlier | 177.019 | 0.9528 | 0.944 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rtn_group` | 3 | outlier | outlier | 57.674 | 0.3873 | 0.792 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rtn_group` | 4 | outlier | outlier | 30.413 | 0.1511 | 0.569 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rtn_group` | 4 | prose | code_tool | 35.069 | 0.1852 | 0.597 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rtn_group` | 4 | code_tool | code_tool | 35.069 | 0.1852 | 0.597 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rtn_group` | 8 | outlier | outlier | 21.848 | 0.0024 | 0.035 | 1.00 | 1.00 | 1.00 | 1.00 |
| `smoothquant` | 2 | outlier | outlier | 238.352 | 0.9361 | 0.979 | 0.00 | 0.00 | 0.00 | 0.00 |
| `smoothquant` | 3 | outlier | outlier | 54.008 | 0.3235 | 0.736 | 0.00 | 0.00 | 0.00 | 0.00 |
| `smoothquant` | 4 | outlier | outlier | 30.411 | 0.1267 | 0.500 | 0.00 | 0.00 | 0.00 | 0.00 |
| `smoothquant` | 4 | prose | code_tool | 30.957 | 0.1319 | 0.569 | 0.00 | 0.00 | 0.00 | 0.00 |
| `smoothquant` | 4 | code_tool | code_tool | 31.389 | 0.1350 | 0.576 | 0.00 | 0.00 | 0.00 | 0.00 |
| `smoothquant` | 8 | outlier | outlier | 22.006 | 0.0012 | 0.021 | 1.00 | 1.00 | 1.00 | 1.00 |
| `gptq` | 2 | outlier | outlier | 235.417 | 1.0991 | 0.972 | 0.00 | 0.00 | 0.00 | 0.00 |
| `gptq` | 3 | outlier | outlier | 42.297 | 0.2414 | 0.632 | 0.00 | 0.00 | 0.00 | 0.00 |
| `gptq` | 4 | outlier | outlier | 27.855 | 0.0885 | 0.507 | 0.00 | 0.00 | 0.00 | 0.00 |
| `gptq` | 4 | prose | code_tool | 29.349 | 0.1120 | 0.479 | 0.00 | 0.00 | 0.00 | 0.00 |
| `gptq` | 4 | code_tool | code_tool | 28.946 | 0.0988 | 0.438 | 0.00 | 0.00 | 0.00 | 0.00 |
| `gptq` | 8 | outlier | outlier | 22.033 | 0.0005 | 0.014 | 1.00 | 1.00 | 1.00 | 1.00 |
| `awq` | 2 | outlier | outlier | 141.803 | 0.7781 | 0.958 | 0.00 | 0.00 | 0.00 | 0.00 |
| `awq` | 3 | outlier | outlier | 40.371 | 0.2822 | 0.743 | 0.00 | 0.00 | 0.00 | 0.00 |
| `awq` | 4 | outlier | outlier | 26.529 | 0.0946 | 0.465 | 0.00 | 0.00 | 0.00 | 0.00 |
| `awq` | 4 | prose | code_tool | 28.818 | 0.1001 | 0.514 | 0.00 | 0.00 | 0.00 | 0.00 |
| `awq` | 4 | code_tool | code_tool | 30.681 | 0.1091 | 0.535 | 0.00 | 0.00 | 0.00 | 0.00 |
| `awq` | 8 | outlier | outlier | 22.084 | 0.0006 | 0.049 | 1.00 | 1.00 | 1.00 | 1.00 |
| `quarot` | 2 | outlier | outlier | 368.118 | 1.0051 | 1.000 | 0.00 | 0.00 | 0.00 | 0.00 |
| `quarot` | 3 | outlier | outlier | 57.285 | 0.3697 | 0.840 | 0.00 | 0.00 | 0.00 | 0.00 |
| `quarot` | 4 | outlier | outlier | 30.151 | 0.1448 | 0.535 | 0.00 | 0.00 | 0.00 | 0.00 |
| `quarot` | 4 | prose | code_tool | 37.676 | 0.1670 | 0.694 | 0.00 | 0.00 | 0.00 | 0.00 |
| `quarot` | 4 | code_tool | code_tool | 37.676 | 0.1670 | 0.694 | 0.00 | 0.00 | 0.00 | 0.00 |
| `quarot` | 8 | outlier | outlier | 21.986 | 0.0013 | 0.021 | 1.00 | 1.00 | 1.00 | 1.00 |

### Mixed-Precision Allocation (`results/sensitivity.jsonl`)

| Budget (bpw) | Achieved (bpw) | Metric | FP16 Saved (%) | Est. Total Loss | Layers (2/3/4/8 bit) |
| ---: | ---: | --- | ---: | ---: | --- |
| 3.50 | 3.500 | kl | 78.1% | 0.28461 | 2/12/9/2 |
| 3.50 | 3.471 | mse | 78.3% | 5.43878 | 1/7/17/0 |
| 4.00 | 4.000 | kl | 75.0% | 0.14817 | 0/10/11/4 |
| 4.00 | 4.000 | mse | 75.0% | 2.59441 | 0/0/25/0 |
| 4.50 | 4.471 | kl | 72.1% | 0.08556 | 0/4/15/6 |
| 4.50 | 4.471 | mse | 72.1% | 2.00918 | 0/0/21/4 |

### Measured on Colab Pro GPU (Real Open-Weight Models)

Real GPU runs from `results/colab/*.jsonl` (`is_simulated=false`). Kept separate from the local synthetic tables above.

| Model | GPU | Method | Bits | PPL | JSON | Tool | Needle | Peak VRAM (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | `fp16` | 16 | 19.358 | 1.00 | 1.00 | 1.00 | 3254 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | `rtn` | 4 | 21.409 | 1.00 | 0.67 | 1.00 | 3379 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | `rtn` | 8 | 19.365 | 1.00 | 1.00 | 1.00 | 3524 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | `smoothquant` | 4 | 53.303 | 0.00 | 0.00 | 0.50 | 3524 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | `smoothquant` | 8 | 19.541 | 1.00 | 1.00 | 1.00 | 3590 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | `awq` | 4 | 23.306 | 1.00 | 0.67 | 1.00 | 3590 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | `awq` | 8 | 19.413 | 1.00 | 1.00 | 1.00 | 3656 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | `gptq` | 4 | 22.786 | 0.83 | 0.67 | 1.00 | 7782 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | `gptq` | 8 | 19.349 | 1.00 | 1.00 | 1.00 | 7782 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | `quarot` | 4 | 22.727 | 0.67 | 0.00 | 1.00 | 4024 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | `quarot` | 8 | 19.316 | 1.00 | 1.00 | 1.00 | 4024 |
