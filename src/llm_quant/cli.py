"""Command-line interface for `llm-quant`."""

from __future__ import annotations

import argparse
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from llm_quant.algorithms.awq import awq_quantize
from llm_quant.algorithms.gptq import gptq_quantize
from llm_quant.algorithms.quarot import quarot_quantize
from llm_quant.algorithms.rtn import effective_bits_overhead, quantize_activation_rtn, quantize_rtn
from llm_quant.algorithms.smoothquant import smoothquant_quantize
from llm_quant.cliff_suite import EVAL_SUITE_VERSION, MethodName, evaluate_cliff
from llm_quant.contract import (
    InferenceContractRecord,
    MemoryMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    detect_hardware,
    utc_now_iso,
    write_records,
)
from llm_quant.export import QuantizedLayerPayload, export_quantized
from llm_quant.model_harness import (
    CalibrationDomain,
    TinyModelConfig,
    TinyOutlierLM,
    configure_threads,
    generate_outlier_matrix,
    generate_synthetic_tokens,
)
from llm_quant.report import generate_reports
from llm_quant.sensitivity import allocate_mixed_precision, profile_model_sensitivity

ExportMethod = Literal["rtn", "smoothquant", "awq", "gptq", "quarot"]


def _make_run_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _cmd_demo(args: argparse.Namespace) -> int:
    configure_threads(4)
    w, x = generate_outlier_matrix(
        n_samples=256,
        out_features=128,
        in_features=128,
        outlier_channels=(3, 19, 47, 91),
        outlier_scale=25.0,
        seed=args.seed,
    )
    y_ref = x @ w.T
    bits = int(args.bits)

    rtn_t = quantize_rtn(w, bits=bits, granularity="per_tensor", symmetric=True)
    rtn_t_mse = float((y_ref - (x @ rtn_t.dequantized.T)).pow(2).mean().item())
    x_q_naive = quantize_activation_rtn(x, bits=bits, granularity="per_tensor", symmetric=True)
    rtn_wa_mse = float((y_ref - (x_q_naive @ rtn_t.dequantized.T)).pow(2).mean().item())

    rtn_g = quantize_rtn(w, bits=bits, granularity="per_group", group_size=64, symmetric=True)
    rtn_g_mse = float((y_ref - (x @ rtn_g.dequantized.T)).pow(2).mean().item())

    sq = smoothquant_quantize(
        w, x, bits=bits, act_bits=bits, alpha=0.5, granularity="per_channel", symmetric=True
    )
    gptq = gptq_quantize(w, x, bits=bits, group_size=64, block_size=64, percdamp=0.01)
    awq = awq_quantize(w, x, bits=bits, granularity="per_group", group_size=64, n_grid=20)
    qr = quarot_quantize(
        w,
        x,
        bits=bits,
        act_bits=bits,
        granularity="per_group",
        group_size=64,
        seed=args.seed,
    )

    print(f"llm-quant demo (synthetic outlier matrix 128x128, {bits}-bit, seed={args.seed})")
    print(f"{'Method':<18} {'Mode':<8} {'Output MSE':>12}")
    print("-" * 40)
    print(f"{'rtn_tensor':<18} {'W-only':<8} {rtn_t_mse:>12.6f}")
    print(f"{'rtn_tensor_wa':<18} {'W+A':<8} {rtn_wa_mse:>12.6f}")
    print(f"{'rtn_group64':<18} {'W-only':<8} {rtn_g_mse:>12.6f}")
    print(f"{'smoothquant':<18} {'W+A':<8} {sq.mse:>12.6f}")
    print(f"{'gptq':<18} {'W-only':<8} {gptq.mse:>12.6f}")
    print(f"{'awq':<18} {'W-only':<8} {awq.mse:>12.6f}")
    print(f"{'quarot':<18} {'W+A':<8} {qr.mse:>12.6f}")
    print(
        f"\nQuaRot activation kurtosis: {qr.act_kurtosis_before:.2f} -> "
        f"{qr.act_kurtosis_after:.2f} "
        f"(outlier ratio: {qr.outlier_ratio_before:.2f} -> {qr.outlier_ratio_after:.2f})"
    )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    configure_threads(4)
    w, x = generate_outlier_matrix(
        n_samples=256,
        out_features=128,
        in_features=128,
        outlier_channels=(3, 19, 47, 91),
        outlier_scale=25.0,
        seed=args.seed,
    )
    y_ref = x @ w.T
    hw = detect_hardware(is_simulated=True)
    run_id = _make_run_id("bench")
    records: list[InferenceContractRecord] = []

    for bits in args.bits:
        rtn_t = quantize_rtn(w, bits=bits, granularity="per_tensor", symmetric=True)
        mse_t = float((y_ref - (x @ rtn_t.dequantized.T)).pow(2).mean().item())
        x_q_naive = quantize_activation_rtn(x, bits=bits, granularity="per_tensor", symmetric=True)
        mse_wa = float((y_ref - (x_q_naive @ rtn_t.dequantized.T)).pow(2).mean().item())
        rtn_g = quantize_rtn(w, bits=bits, granularity="per_group", group_size=64, symmetric=True)
        mse_g = float((y_ref - (x @ rtn_g.dequantized.T)).pow(2).mean().item())
        sq = smoothquant_quantize(
            w, x, bits=bits, act_bits=bits, alpha=0.5, granularity="per_channel", symmetric=True
        )
        gptq = gptq_quantize(w, x, bits=bits, group_size=64, block_size=64, percdamp=0.01)
        awq = awq_quantize(w, x, bits=bits, granularity="per_group", group_size=64, n_grid=20)
        qr = quarot_quantize(
            w,
            x,
            bits=bits,
            act_bits=bits,
            granularity="per_group",
            group_size=64,
            seed=args.seed,
        )

        rows = [
            ("rtn_tensor", "per_tensor", w.numel(), mse_t, False, {}),
            ("rtn_tensor_wa", "per_tensor", w.numel(), mse_wa, True, {"act_bits": bits}),
            ("rtn_group64", "per_group", 64, mse_g, False, {}),
            (
                "smoothquant",
                "per_channel",
                w.shape[1],
                sq.mse,
                True,
                {"act_bits": bits, "alpha": sq.alpha, "weight_only_mse": sq.weight_only_mse},
            ),
            ("gptq", "per_group", 64, gptq.mse, False, {"damp": gptq.damp}),
            ("awq", "per_group", 64, awq.mse, False, {"best_ratio": awq.best_ratio}),
            (
                "quarot",
                "per_group",
                64,
                qr.mse,
                True,
                {
                    "act_bits": bits,
                    "kurtosis_before": round(qr.act_kurtosis_before, 3),
                    "kurtosis_after": round(qr.act_kurtosis_after, 3),
                    "outlier_ratio_before": round(qr.outlier_ratio_before, 3),
                    "outlier_ratio_after": round(qr.outlier_ratio_after, 3),
                },
            ),
        ]

        for method, gran, gs, mse_val, is_wa, extra in rows:
            eff_bpw = effective_bits_overhead(bits, gs, symmetric=True)
            weights_mb = (w.numel() * eff_bpw) / (8.0 * 1024.0 * 1024.0)
            records.append(
                InferenceContractRecord(
                    run_id=run_id,
                    timestamp_utc=utc_now_iso(),
                    hardware=hw,
                    model=ModelInfo(
                        name="synthetic-outlier-linear-128x128",
                        params_m=w.numel() / 1e6,
                        weight_bits=float(bits),
                        kv_bits=16.0,
                        backend="pytorch",
                    ),
                    config=RunConfig(
                        method=method,
                        calibration_source="synthetic_outlier",
                        context_len=256,
                        batch_size=1,
                        seed=args.seed,
                        extra={
                            "granularity": gran,
                            "group_size": gs,
                            "effective_bpw": round(eff_bpw, 4),
                            "quantize_activations": is_wa,
                            **extra,
                        },
                    ),
                    quality=QualityMetrics(
                        suite="synthetic-outlier-mse/v1",
                        metric="output_mse",
                        value=mse_val,
                        n=256,
                    ),
                    memory=MemoryMetrics(weights_mb=weights_mb),
                )
            )

    out_path = Path(args.output)
    count = write_records(out_path, records)
    print(f"Wrote {count} benchmark records to {out_path}")
    return 0


def _cmd_cliff(args: argparse.Namespace) -> int:
    configure_threads(4)
    model = TinyOutlierLM(TinyModelConfig(seed=args.seed))
    hw = detect_hardware(is_simulated=True)
    run_id = _make_run_id("cliff")
    records: list[InferenceContractRecord] = []

    methods: list[MethodName] = [
        "rtn_tensor",
        "rtn_group",
        "smoothquant",
        "gptq",
        "awq",
        "quarot",
    ]
    eval_pairs: list[tuple[CalibrationDomain, CalibrationDomain]] = [
        ("outlier", "outlier"),
        ("prose", "code_tool"),
        ("code_tool", "code_tool"),
    ]

    for method in methods:
        for bits in args.bits:
            for calib_dom, eval_dom in eval_pairs:
                if bits != 4 and (calib_dom, eval_dom) != ("outlier", "outlier"):
                    continue
                res = evaluate_cliff(
                    model,
                    method=method,
                    bits=bits,
                    calibration_domain=calib_dom,
                    eval_domain=eval_dom,
                    group_size=64,
                    seed=args.seed,
                )
                records.append(
                    InferenceContractRecord(
                        run_id=run_id,
                        timestamp_utc=utc_now_iso(),
                        hardware=hw,
                        model=ModelInfo(
                            name="tiny-outlier-lm",
                            params_m=model.param_count() / 1e6,
                            weight_bits=float(bits),
                            kv_bits=16.0,
                            backend="pytorch",
                        ),
                        config=RunConfig(
                            method=method,
                            calibration_source=calib_dom,
                            context_len=24,
                            batch_size=6,
                            seed=args.seed,
                            extra={
                                "eval_domain": eval_dom,
                                "scoring_mode": res.scoring_mode,
                                "is_simulated": res.is_simulated,
                                "logit_kl": res.logit_kl,
                                "top1_flip_rate": res.top1_flip_rate,
                                "arithmetic_exact_rate": res.arithmetic_exact_rate,
                                "avg_layer_mse": res.avg_layer_mse,
                            },
                        ),
                        quality=QualityMetrics(
                            suite=EVAL_SUITE_VERSION,
                            metric="tool_arg_exact_rate",
                            value=res.tool_arg_exact_rate,
                            n=res.n_items,
                            perplexity=res.perplexity,
                            json_valid_rate=res.json_valid_rate,
                            tool_arg_exact_rate=res.tool_arg_exact_rate,
                            needle_recall=res.needle_recall,
                        ),
                    )
                )

    out_path = Path(args.output)
    count = write_records(out_path, records)
    print(f"Wrote {count} cliff records to {out_path}")
    return 0


def _cmd_sensitivity(args: argparse.Namespace) -> int:
    configure_threads(4)
    model = TinyOutlierLM(TinyModelConfig(seed=args.seed))
    tokens = generate_synthetic_tokens(
        "outlier", batch_size=6, seq_len=24, vocab_size=model.config.vocab_size, seed=args.seed
    )
    layers = profile_model_sensitivity(model, tokens, candidate_bits=(2, 3, 4, 8), group_size=64)
    hw = detect_hardware(is_simulated=True)
    run_id = _make_run_id("sens")
    records: list[InferenceContractRecord] = []

    for budget in args.budgets:
        for metric in ("kl", "mse"):
            plan = allocate_mixed_precision(
                layers, target_avg_bits=float(budget), candidate_bits=(2, 3, 4, 8), metric=metric
            )
            hist: dict[str, int] = {"2": 0, "3": 0, "4": 0, "8": 0}
            for assigned_b in plan.bits_by_layer.values():
                hist[str(assigned_b)] = hist.get(str(assigned_b), 0) + 1
            records.append(
                InferenceContractRecord(
                    run_id=run_id,
                    timestamp_utc=utc_now_iso(),
                    hardware=hw,
                    model=ModelInfo(
                        name="tiny-outlier-lm",
                        params_m=model.param_count() / 1e6,
                        weight_bits=plan.achieved_avg_bits,
                        kv_bits=16.0,
                        backend="pytorch",
                    ),
                    config=RunConfig(
                        method="greedy_mixed_precision",
                        calibration_source="outlier",
                        context_len=24,
                        batch_size=6,
                        seed=args.seed,
                        extra={
                            "target_avg_bits": plan.target_avg_bits,
                            "achieved_avg_bits": plan.achieved_avg_bits,
                            "fp16_bits_saved_pct": round(plan.fp16_bits_saved_pct, 2),
                            "allocation_metric": metric,
                            "bit_histogram": hist,
                            "bits_by_layer": plan.bits_by_layer,
                        },
                    ),
                    quality=QualityMetrics(
                        suite="sensitivity-profile/v1",
                        metric=f"total_{metric}_loss",
                        value=plan.estimated_total_loss,
                        n=len(layers),
                    ),
                )
            )

    out_path = Path(args.output)
    count = write_records(out_path, records)
    print(f"Wrote {count} sensitivity records to {out_path}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    configure_threads(4)
    model = TinyOutlierLM(TinyModelConfig(seed=args.seed))
    calib = generate_synthetic_tokens(
        "outlier", batch_size=6, seq_len=24, vocab_size=model.config.vocab_size, seed=args.seed
    )
    layer_inputs = model.capture_layer_inputs(calib)
    method: ExportMethod = args.method
    bits = int(args.bits)
    group_size = int(args.group_size)
    payloads: list[QuantizedLayerPayload] = []

    for name, module in model.named_quantizable_linears():
        w = module.weight.detach()
        x = layer_inputs[name]
        y_ref = x @ w.T

        smooth_np: np.ndarray[Any, Any] | None = None
        zero_np: np.ndarray[Any, Any] | None = None

        if method == "rtn":
            qw = quantize_rtn(
                w, bits=bits, granularity="per_group", group_size=group_size, symmetric=True
            )
            w_np = qw.dequantized.numpy().astype(np.float32)
            s_np = qw.scales.numpy().astype(np.float32)
            if qw.zeros is not None:
                zero_np = qw.zeros.numpy().astype(np.float32)
            mse = float((y_ref - (x @ qw.dequantized.T)).pow(2).mean().item())
        elif method == "smoothquant":
            res_sq = smoothquant_quantize(
                w, x, bits=bits, act_bits=bits, alpha=0.5, granularity="per_channel"
            )
            w_np = res_sq.dequantized.numpy().astype(np.float32)
            s_np = res_sq.scales.numpy().astype(np.float32)
            smooth_np = res_sq.smooth_scales.numpy().astype(np.float32)
            if res_sq.zeros is not None:
                zero_np = res_sq.zeros.numpy().astype(np.float32)
            mse = res_sq.mse
        elif method == "awq":
            res_awq = awq_quantize(
                w, x, bits=bits, granularity="per_group", group_size=group_size, n_grid=12
            )
            w_np = res_awq.dequantized.numpy().astype(np.float32)
            s_np = res_awq.scales.numpy().astype(np.float32)
            smooth_np = res_awq.smooth_scales.numpy().astype(np.float32)
            if res_awq.zeros is not None:
                zero_np = res_awq.zeros.numpy().astype(np.float32)
            mse = res_awq.mse
        elif method == "gptq":
            res_gptq = gptq_quantize(w, x, bits=bits, group_size=group_size, block_size=64)
            w_np = res_gptq.dequantized.numpy().astype(np.float32)
            s_np = res_gptq.scales.numpy().astype(np.float32)
            if res_gptq.zeros is not None:
                zero_np = res_gptq.zeros.numpy().astype(np.float32)
            mse = res_gptq.mse
        elif method == "quarot":
            res_qr = quarot_quantize(
                w,
                x,
                bits=bits,
                act_bits=bits,
                granularity="per_group",
                group_size=group_size,
                seed=args.seed,
            )
            w_np = res_qr.dequantized.numpy().astype(np.float32)
            s_np = res_qr.scales.numpy().astype(np.float32)
            if res_qr.zeros is not None:
                zero_np = res_qr.zeros.numpy().astype(np.float32)
            mse = res_qr.mse
        else:
            raise ValueError(f"Unsupported export method: {method!r}")

        payloads.append(
            QuantizedLayerPayload(
                name=name,
                weight=w_np,
                scale=s_np,
                smooth=smooth_np,
                zero=zero_np,
                mse=mse,
            )
        )

    out_dir = Path(args.output_dir)
    manifest = export_quantized(
        out_dir,
        method=method,
        bits=bits,
        group_size=group_size,
        source_model="tiny-outlier-lm",
        layers=payloads,
    )
    print(
        f"Exported {len(manifest.layers)} layers ({manifest.method}, {manifest.bits}-bit) "
        f"to {out_dir}"
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    readme_path = Path(args.readme) if args.readme else None
    svg_path = Path(args.svg) if args.svg else None
    out = generate_reports(results_dir=results_dir, readme_path=readme_path, svg_path=svg_path)
    print(f"Generated report at {out}")
    if svg_path is not None:
        print(f"Generated chart at {svg_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-quant",
        description="Post-training quantization experiments, cliff profiling, and export.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a quick comparison on a synthetic outlier matrix.")
    p_demo.add_argument("--bits", type=int, default=4, choices=(2, 3, 4, 8))
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.set_defaults(func=_cmd_demo)

    p_bench = sub.add_parser("benchmark", help="Write algorithm benchmark JSONL records.")
    p_bench.add_argument("--bits", type=int, nargs="+", default=[3, 4, 8])
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--output", default="results/benchmark.jsonl")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_cliff = sub.add_parser("cliff", help="Run behavioral cliff suite and calibration ablation.")
    p_cliff.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4, 8])
    p_cliff.add_argument("--seed", type=int, default=42)
    p_cliff.add_argument("--output", default="results/cliff.jsonl")
    p_cliff.set_defaults(func=_cmd_cliff)

    p_sens = sub.add_parser("sensitivity", help="Profile layers and allocate mixed precision.")
    p_sens.add_argument("--budgets", type=float, nargs="+", default=[3.5, 4.0, 4.5])
    p_sens.add_argument("--seed", type=int, default=42)
    p_sens.add_argument("--output", default="results/sensitivity.jsonl")
    p_sens.set_defaults(func=_cmd_sensitivity)

    p_exp = sub.add_parser("export", help="Export quantized TinyOutlierLM in quant-export/v1.")
    p_exp.add_argument(
        "--method",
        default="smoothquant",
        choices=("rtn", "smoothquant", "awq", "gptq", "quarot"),
    )
    p_exp.add_argument("--bits", type=int, default=4, choices=(2, 3, 4, 8))
    p_exp.add_argument("--group-size", type=int, default=64)
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.add_argument("--output-dir", default="results/sample_export")
    p_exp.set_defaults(func=_cmd_export)

    p_rep = sub.add_parser("report", help="Build RESULTS.md, SVG chart, and README tables.")
    p_rep.add_argument("--results-dir", default="results")
    p_rep.add_argument("--readme", default="README.md")
    p_rep.add_argument("--svg", default="docs/quant_cliff.svg")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = args.func
    return int(func(args))


if __name__ == "__main__":
    sys.exit(main())
