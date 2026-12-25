"""Colab Pro GPU evaluation runner for ungated Qwen2.5-Instruct models.

Targets `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-7B-Instruct` on L4/A100 GPUs.
Writes validated `inference-contract/v1` JSONL records under `results/colab/`.
Requires optional Colab dependencies: `pip install -e ".[colab]"`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import uuid
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from llm_quant.algorithms.awq import awq_quantize
from llm_quant.algorithms.gptq import gptq_quantize
from llm_quant.algorithms.quarot import quarot_quantize
from llm_quant.algorithms.rtn import quantize_rtn
from llm_quant.algorithms.smoothquant import smoothquant_quantize
from llm_quant.contract import (
    HardwareInfo,
    InferenceContractRecord,
    LatencyMetrics,
    MemoryMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    append_record,
    utc_now_iso,
)
from llm_quant.export import QuantizedLayerPayload, export_quantized

CALIB_PROMPTS = [
    '{"tool": "get_weather", "args": {"city": "Seattle", "units": "celsius"}}',
    '{"tool": "query_sales", "args": {"region": "EMEA", "quarter": "Q3"}}',
    (
        "Explain why post-training quantization shifts outlier channels "
        "between activations and weights."
    ),
    "Write a Python function that parses a JSON line and checks required integer fields.",
]

EVAL_PROMPTS = [
    (
        "Return only a JSON object with keys city and unit for Seattle in celsius.",
        '{"city": "Seattle", "unit": "celsius"}',
    ),
    (
        "Return only a JSON object with keys service and status for billing ok.",
        '{"service": "billing", "status": "ok"}',
    ),
    (
        "Remember code KEY-7391. Return only the code.",
        "KEY-7391",
    ),
]


def _detect_cuda_hardware() -> HardwareInfo:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        name = str(props.name)
        mem_gb = round(float(props.total_memory) / (1024**3), 2)
        bw_gbps = 300.0
        lower = name.lower()
        if "a100" in lower:
            bw_gbps = 1935.0 if mem_gb > 50 else 1555.0
        elif "l4" in lower:
            bw_gbps = 300.0
        elif "t4" in lower:
            bw_gbps = 320.0
        return HardwareInfo(
            device="cuda",
            chip_or_gpu=name,
            memory_gb=mem_gb,
            theoretical_bw_gbps=bw_gbps,
            load_avg_1m=0.0,
            is_simulated=False,
        )
    return HardwareInfo(
        device="cpu",
        chip_or_gpu="cpu-fallback",
        memory_gb=16.0,
        theoretical_bw_gbps=50.0,
        load_avg_1m=0.0,
        is_simulated=False,
    )


def _import_transformers() -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Colab runner requires 'transformers'. Install with: pip install -e '.[colab]'"
        ) from exc
    return AutoModelForCausalLM, AutoTokenizer


def _capture_linear_inputs(
    model: nn.Module, inputs: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    captured: dict[str, torch.Tensor] = {}
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and "lm_head" not in name:

            def _make_hook(layer_name: str) -> Any:
                def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                    x = inp[0].detach().to(device="cpu", dtype=torch.float32)
                    x_2d = x.reshape(-1, x.shape[-1])
                    if layer_name not in captured:
                        captured[layer_name] = x_2d
                    else:
                        captured[layer_name] = torch.cat([captured[layer_name], x_2d], dim=0)[:512]

                return _hook

            handles.append(module.register_forward_pre_hook(_make_hook(name)))
    try:
        with torch.no_grad():
            model(**inputs)
    finally:
        for handle in handles:
            handle.remove()
    return captured


def _evaluate_model(
    model: nn.Module,
    tokenizer: Any,
    device: str,
) -> tuple[float, float, float, float, float]:
    # Perplexity on held-out calibration/eval text
    eval_text = " ".join(p for p, _ in EVAL_PROMPTS)
    enc = tokenizer(eval_text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**enc, labels=enc["input_ids"])
        ppl = float(math.exp(min(float(out.loss.item()), 20.0)))

    json_hits = 0
    tool_hits = 0
    needle_hits = 0
    ttfts: list[float] = []

    for idx, (prompt, expected) in enumerate(EVAL_PROMPTS):
        prompt_enc = tokenizer(prompt, return_tensors="pt").to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **prompt_enc,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ttfts.append(dt_ms)
        reply = tokenizer.decode(
            gen[0][prompt_enc["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        if idx in (0, 1):
            try:
                parsed = json.loads(reply)
                if isinstance(parsed, dict):
                    json_hits += 1
                    if parsed == json.loads(expected):
                        tool_hits += 1
            except json.JSONDecodeError:
                pass
        else:
            if expected in reply:
                needle_hits += 1

    ttft_med = sorted(ttfts)[len(ttfts) // 2]
    return ppl, json_hits / 2.0, tool_hits / 2.0, float(needle_hits), ttft_med


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real-LLM quantization sweeps on Colab GPU.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["fp16", "rtn", "smoothquant", "awq", "gptq", "quarot"],
    )
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--output-dir", default="results/colab")
    parser.add_argument("--export-dir", default="")
    args = parser.parse_args()

    AutoModelForCausalLM, AutoTokenizer = _import_transformers()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    hw = _detect_cuda_hardware()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{args.model.replace('/', '__')}.jsonl"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    calib_enc = tokenizer(CALIB_PROMPTS, return_tensors="pt", padding=True).to(device)
    run_id = f"colab-{uuid.uuid4().hex[:8]}"

    for method in args.methods:
        bit_list = [16] if method == "fp16" else args.bits
        for bits in bit_list:
            model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
            model.eval()
            params_m = sum(p.numel() for p in model.parameters()) / 1e6
            export_payloads: list[QuantizedLayerPayload] = []

            if method != "fp16":
                layer_inputs = _capture_linear_inputs(model, calib_enc)
                with torch.no_grad():
                    for name, module in model.named_modules():
                        if not isinstance(module, nn.Linear) or name not in layer_inputs:
                            continue
                        w_cpu = module.weight.detach().to(device="cpu", dtype=torch.float32)
                        x_cpu = layer_inputs[name]
                        smooth_np = None
                        mse = 0.0
                        if method == "rtn":
                            res = quantize_rtn(
                                w_cpu,
                                bits=bits,
                                granularity="per_group",
                                group_size=args.group_size,
                            )
                            deq = res.dequantized
                            scale_np = res.scales.numpy()
                            y_ref = x_cpu @ w_cpu.T
                            mse = float((y_ref - (x_cpu @ deq.T)).pow(2).mean().item())
                        elif method == "smoothquant":
                            res_sq = smoothquant_quantize(
                                w_cpu,
                                x_cpu,
                                bits=bits,
                                act_bits=bits,
                                granularity="per_channel",
                            )
                            deq = res_sq.dequantized
                            scale_np = res_sq.scales.numpy()
                            smooth_np = res_sq.smooth_scales.numpy()
                            mse = res_sq.mse
                        elif method == "awq":
                            res_awq = awq_quantize(
                                w_cpu,
                                x_cpu,
                                bits=bits,
                                granularity="per_group",
                                group_size=args.group_size,
                                n_grid=10,
                            )
                            deq = res_awq.dequantized
                            scale_np = res_awq.scales.numpy()
                            smooth_np = res_awq.smooth_scales.numpy()
                            mse = res_awq.mse
                        elif method == "gptq":
                            res_gptq = gptq_quantize(
                                w_cpu,
                                x_cpu,
                                bits=bits,
                                group_size=args.group_size,
                                block_size=128,
                            )
                            deq = res_gptq.dequantized
                            scale_np = res_gptq.scales.numpy()
                            mse = res_gptq.mse
                        elif method == "quarot":
                            res_qr = quarot_quantize(
                                w_cpu,
                                x_cpu,
                                bits=bits,
                                act_bits=bits,
                                granularity="per_group",
                                group_size=args.group_size,
                            )
                            deq = res_qr.dequantized
                            scale_np = res_qr.scales.numpy()
                            mse = res_qr.mse
                        else:
                            raise ValueError(f"Unknown method: {method}")

                        module.weight.copy_(deq.to(device=device, dtype=dtype))
                        if args.export_dir and len(export_payloads) < 8:
                            export_payloads.append(
                                QuantizedLayerPayload(
                                    name=name,
                                    weight=deq.numpy().astype("float32"),
                                    scale=scale_np.astype("float32"),
                                    smooth=(
                                        smooth_np.astype("float32")
                                        if smooth_np is not None
                                        else None
                                    ),
                                    mse=mse,
                                )
                            )

                if (
                    args.export_dir
                    and export_payloads
                    and method == args.methods[-1]
                    and bits == bit_list[0]
                ):
                    export_quantized(
                        Path(args.export_dir),
                        method=method,
                        bits=bits,
                        group_size=args.group_size,
                        source_model=args.model,
                        layers=export_payloads,
                    )

            ppl, json_rate, tool_rate, needle_rate, ttft_ms = _evaluate_model(
                model, tokenizer, device
            )
            peak_ram = (
                float(torch.cuda.max_memory_allocated()) / (1024**2) if device == "cuda" else None
            )
            record = InferenceContractRecord(
                run_id=run_id,
                timestamp_utc=utc_now_iso(),
                hardware=hw,
                model=ModelInfo(
                    name=args.model,
                    params_m=round(params_m, 2),
                    weight_bits=float(bits),
                    kv_bits=16.0,
                    backend="pytorch",
                ),
                config=RunConfig(
                    method=method,
                    calibration_source="colab_prompts",
                    context_len=int(calib_enc["input_ids"].shape[1]),
                    batch_size=len(CALIB_PROMPTS),
                    extra={"group_size": args.group_size},
                ),
                quality=QualityMetrics(
                    suite="colab-behavioral/v1",
                    metric="tool_arg_exact_rate",
                    value=tool_rate,
                    n=len(EVAL_PROMPTS),
                    perplexity=ppl,
                    json_valid_rate=json_rate,
                    tool_arg_exact_rate=tool_rate,
                    needle_recall=needle_rate,
                ),
                latency=LatencyMetrics(ttft_ms_p50=ttft_ms),
                memory=MemoryMetrics(
                    peak_ram_mb=peak_ram,
                    weights_mb=(params_m * 1e6 * bits) / (8.0 * 1024.0 * 1024.0),
                ),
            )
            append_record(jsonl_path, record)
            print(
                f"[{method} {bits}b] ppl={ppl:.3f} json={json_rate:.2f} "
                f"tool={tool_rate:.2f} needle={needle_rate:.2f}"
            )
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

    print(f"Saved Colab records to {jsonl_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
