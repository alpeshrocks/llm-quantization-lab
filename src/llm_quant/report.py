"""Generate RESULTS.md, docs/quant_cliff.svg, and README.md marker updates from JSONL."""

from __future__ import annotations

import html
import re
from pathlib import Path

from llm_quant.contract import InferenceContractRecord, read_records

COLAB_COMMANDS = """```bash
# On Colab Pro (L4 or A100):
pip install -e ".[colab]"
python scripts/run_colab.py --model Qwen/Qwen2.5-1.5B-Instruct --bits 4 8 --output-dir results/colab
python scripts/run_colab.py --model Qwen/Qwen2.5-7B-Instruct --bits 4 8 --output-dir results/colab
```"""

RESULTS_START_MARKER = "<!-- results:start -->"
RESULTS_END_MARKER = "<!-- results:end -->"


def _load_optional(path: Path) -> list[InferenceContractRecord]:
    if not path.is_file():
        return []
    return read_records(path)


def _format_benchmark_table(records: list[InferenceContractRecord]) -> str:
    if not records:
        return "_No benchmark records found (`results/benchmark.jsonl`)._\n"
    lines = [
        "| Method | Bits | Granularity | Eff. bpw | Output MSE | W+A Mode | Source |",
        "| --- | ---: | --- | ---: | ---: | --- | --- |",
    ]
    for rec in records:
        if rec.quality is None:
            continue
        extra = rec.config.extra
        gran = str(extra.get("granularity", "n/a"))
        eff_bpw = float(extra.get("effective_bpw", rec.model.weight_bits))
        wa_mode = "W+A" if extra.get("quantize_activations", False) else "W-only"
        sim = "synthetic" if rec.hardware.is_simulated else rec.hardware.device
        lines.append(
            f"| `{rec.config.method}` | {rec.model.weight_bits:.0f} | {gran} | "
            f"{eff_bpw:.2f} | {rec.quality.value:.6f} | {wa_mode} | {sim} |"
        )
    return "\n".join(lines) + "\n"


def _format_cliff_table(records: list[InferenceContractRecord]) -> str:
    if not records:
        return "_No cliff records found (`results/cliff.jsonl`)._\n"
    lines = [
        "| Method | Bits | Calib | Eval | PPL | KL | Top-1 Flip | JSON | Tool | Needle | Arith |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rec in records:
        if rec.quality is None:
            continue
        extra = rec.config.extra
        calib = str(rec.config.calibration_source or "n/a")
        eval_dom = str(extra.get("eval_domain", "n/a"))
        ppl = f"{rec.quality.perplexity:.3f}" if rec.quality.perplexity is not None else "n/a"
        kl = f"{float(extra.get('logit_kl', 0.0)):.4f}"
        flip = f"{float(extra.get('top1_flip_rate', 0.0)):.3f}"
        j_rate = (
            f"{rec.quality.json_valid_rate:.2f}"
            if rec.quality.json_valid_rate is not None
            else "n/a"
        )
        t_rate = (
            f"{rec.quality.tool_arg_exact_rate:.2f}"
            if rec.quality.tool_arg_exact_rate is not None
            else "n/a"
        )
        n_rate = (
            f"{rec.quality.needle_recall:.2f}" if rec.quality.needle_recall is not None else "n/a"
        )
        a_rate = f"{float(extra.get('arithmetic_exact_rate', 0.0)):.2f}"
        lines.append(
            f"| `{rec.config.method}` | {rec.model.weight_bits:.0f} | {calib} | {eval_dom} | "
            f"{ppl} | {kl} | {flip} | {j_rate} | {t_rate} | {n_rate} | {a_rate} |"
        )
    return "\n".join(lines) + "\n"


def _format_sensitivity_table(records: list[InferenceContractRecord]) -> str:
    if not records:
        return "_No sensitivity records found (`results/sensitivity.jsonl`)._\n"
    lines = [
        "| Budget (bpw) | Achieved (bpw) | Metric | FP16 Saved (%) "
        "| Est. Total Loss | Layers (2/3/4/8 bit) |",
        "| ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for rec in records:
        if rec.quality is None:
            continue
        extra = rec.config.extra
        budget = float(extra.get("target_avg_bits", rec.model.weight_bits))
        achieved = float(extra.get("achieved_avg_bits", rec.model.weight_bits))
        saved = float(extra.get("fp16_bits_saved_pct", 0.0))
        metric = str(extra.get("allocation_metric", rec.quality.metric))
        counts = extra.get("bit_histogram", {})
        hist_str = "/".join(str(counts.get(str(b), 0)) for b in (2, 3, 4, 8))
        lines.append(
            f"| {budget:.2f} | {achieved:.3f} | {metric} | {saved:.1f}% | "
            f"{rec.quality.value:.5f} | {hist_str} |"
        )
    return "\n".join(lines) + "\n"


def _format_colab_table(records: list[InferenceContractRecord]) -> str:
    lines = [
        "| Model | GPU | Method | Bits | PPL | JSON | Tool | Needle | Peak VRAM (MiB) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rec in records:
        q = rec.quality
        ppl = f"{q.perplexity:.3f}" if q and q.perplexity is not None else "n/a"
        j_rate = f"{q.json_valid_rate:.2f}" if q and q.json_valid_rate is not None else "n/a"
        t_rate = (
            f"{q.tool_arg_exact_rate:.2f}" if q and q.tool_arg_exact_rate is not None else "n/a"
        )
        n_rate = f"{q.needle_recall:.2f}" if q and q.needle_recall is not None else "n/a"
        vram = (
            f"{rec.memory.peak_ram_mb:.0f}"
            if rec.memory and rec.memory.peak_ram_mb is not None
            else "n/a"
        )
        lines.append(
            f"| `{rec.model.name}` | `{rec.hardware.chip_or_gpu}` | `{rec.config.method}` | "
            f"{rec.model.weight_bits:.0f} | {ppl} | {j_rate} | {t_rate} | {n_rate} | {vram} |"
        )
    return "\n".join(lines) + "\n"


def build_summary_markdown(
    *,
    bench_records: list[InferenceContractRecord],
    cliff_records: list[InferenceContractRecord],
    sens_records: list[InferenceContractRecord],
    colab_records: list[InferenceContractRecord] | None = None,
) -> str:
    """Render concise Markdown tables shared by RESULTS.md and README.md."""
    parts: list[str] = []

    parts.append("### Local Synthetic Benchmark (`TinyOutlierLM` / Outlier Matrix)\n")
    parts.append(
        "All numbers below are measured locally on CPU using deterministic synthetic "
        "matrices and the untrained `TinyOutlierLM` model (`is_simulated=true`). "
        "They verify algorithmic math and relative error trends, not pretrained LLM quality.\n"
    )
    parts.append(_format_benchmark_table(bench_records))

    parts.append("### Behavioral Cliff & Calibration Mismatch (Synthetic Oracle)\n")
    parts.append(
        "Perplexity, KL divergence, and top-1 flip rate come from actual quantized PyTorch "
        "forward passes on `TinyOutlierLM`. Task pass rates use a deterministic synthetic "
        "oracle coupled to those logit perturbations (`results/cliff.jsonl`).\n"
    )
    parts.append(_format_cliff_table(cliff_records))

    parts.append("### Mixed-Precision Allocation (`results/sensitivity.jsonl`)\n")
    parts.append(_format_sensitivity_table(sens_records))

    if colab_records:
        parts.append("### Measured on Colab Pro GPU (Real Open-Weight Models)\n")
        parts.append(
            "Real GPU runs from `results/colab/*.jsonl` (`is_simulated=false`). "
            "Kept separate from the local synthetic tables above.\n"
        )
        parts.append(_format_colab_table(colab_records))
    else:
        parts.append("### Not yet run (Colab Pro GPU)\n")
        parts.append(
            "Pretrained-LLM measurements on ungated `Qwen/Qwen2.5-1.5B-Instruct` and "
            "`Qwen/Qwen2.5-7B-Instruct` have not been run in this offline environment. "
            "Run on Colab Pro L4/A100 with:\n"
        )
        parts.append(COLAB_COMMANDS + "\n")
    return "\n".join(parts)


def render_quant_cliff_svg(
    cliff_records: list[InferenceContractRecord],
    bench_records: list[InferenceContractRecord],
    output_path: Path,
) -> None:
    """Render a crisp two-panel SVG chart without external plotting dependencies."""
    width, height = 860, 340
    left_panel_x = 58
    left_panel_w = 340
    right_panel_x = 478
    right_panel_w = 340
    top_y = 58
    chart_h = 210

    # Panel 1: 4-bit output MSE by method (log-scaled bar chart)
    four_bit = [
        r for r in bench_records if r.quality is not None and abs(r.model.weight_bits - 4.0) < 0.01
    ]
    if not four_bit:
        four_bit = [r for r in bench_records if r.quality is not None]

    # Panel 2: Behavioral exactness vs bit width (prefer outlier->outlier evals)
    matched_cliff = [
        r
        for r in cliff_records
        if r.quality is not None
        and r.config.calibration_source == "outlier"
        and r.config.extra.get("eval_domain") == "outlier"
    ]
    if not matched_cliff:
        matched_cliff = [r for r in cliff_records if r.quality is not None]

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" '
        'font-family="ui-monospace, SFMono-Regular, Menlo, monospace">',
        f'<rect width="{width}" height="{height}" fill="#fafafa" rx="8"/>',
        '<text x="28" y="28" font-size="14" font-weight="700" fill="#111827">'
        "llm-quantization-lab: Synthetic Outlier MSE and Behavioral Cliff</text>",
        '<text x="28" y="44" font-size="10" fill="#6b7280">'
        "Source: results/benchmark.jsonl &amp; results/cliff.jsonl "
        "(synthetic tiny PyTorch CPU run)</text>",
    ]

    # Left panel frame
    svg.append(
        f'<rect x="{left_panel_x}" y="{top_y}" width="{left_panel_w}" height="{chart_h}" '
        'fill="#ffffff" stroke="#d1d5db"/>'
    )
    svg.append(
        f'<text x="{left_panel_x}" y="{top_y - 8}" font-size="11" font-weight="600" fill="#1f2937">'
        "4-bit Output MSE (lower is better)</text>"
    )

    palette = ["#6b7280", "#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626"]
    if four_bit:
        import math

        vals = [max(r.quality.value, 1e-6) for r in four_bit if r.quality is not None]
        log_vals = [math.log10(v) for v in vals]
        min_l = min(log_vals) - 0.3
        max_l = max(log_vals) + 0.2
        span_l = max(max_l - min_l, 1.0)
        n_bars = len(four_bit)
        slot_w = left_panel_w / max(n_bars, 1)
        bar_w = min(38.0, slot_w * 0.62)

        for idx, rec in enumerate(four_bit):
            if rec.quality is None:
                continue
            v = max(rec.quality.value, 1e-6)
            frac = (math.log10(v) - min_l) / span_l
            bar_h = max(6.0, frac * (chart_h - 24))
            bx = left_panel_x + idx * slot_w + (slot_w - bar_w) / 2.0
            by = top_y + chart_h - bar_h
            color = palette[idx % len(palette)]
            label = html.escape(rec.config.method.replace("_", "\n").split("\n")[0][:9])
            svg.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
                f'fill="{color}" rx="2"/>'
            )
            svg.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" font-size="8.5" '
                f'text-anchor="middle" fill="#111827">{v:.3f}</text>'
            )
            svg.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{top_y + chart_h + 14:.1f}" font-size="8.5" '
                f'text-anchor="middle" fill="#374151">{label}</text>'
            )
    else:
        svg.append(
            f'<text x="{left_panel_x + left_panel_w / 2}" y="{top_y + chart_h / 2}" '
            'font-size="10" text-anchor="middle" fill="#9ca3af">No benchmark data</text>'
        )

    # Right panel frame: tool_arg_exact_rate vs bits grouped by method
    svg.append(
        f'<rect x="{right_panel_x}" y="{top_y}" width="{right_panel_w}" height="{chart_h}" '
        'fill="#ffffff" stroke="#d1d5db"/>'
    )
    svg.append(
        f'<text x="{right_panel_x}" y="{top_y - 8}" font-size="11" '
        'font-weight="600" fill="#1f2937">'
        "Tool-Arg Exactness vs Bits (synthetic oracle)</text>"
    )

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        ty = top_y + chart_h - tick * chart_h
        svg.append(
            f'<line x1="{right_panel_x}" y1="{ty:.1f}" x2="{right_panel_x + right_panel_w}" '
            f'y2="{ty:.1f}" stroke="#f3f4f6"/>'
        )
        svg.append(
            f'<text x="{right_panel_x - 6}" y="{ty + 3:.1f}" font-size="8.5" '
            f'text-anchor="end" fill="#6b7280">{tick:.2f}</text>'
        )

    by_method: dict[str, list[tuple[float, float]]] = {}
    for rec in matched_cliff:
        if rec.quality is None or rec.quality.tool_arg_exact_rate is None:
            continue
        by_method.setdefault(rec.config.method, []).append(
            (rec.model.weight_bits, rec.quality.tool_arg_exact_rate)
        )

    if by_method:
        all_bits = sorted({b for pts in by_method.values() for b, _ in pts})
        min_b = min(all_bits)
        max_b = max(all_bits)
        span_b = max(max_b - min_b, 1.0)
        for b in all_bits:
            bx = right_panel_x + 24 + ((b - min_b) / span_b) * (right_panel_w - 48)
            svg.append(
                f'<text x="{bx:.1f}" y="{top_y + chart_h + 14:.1f}" font-size="8.5" '
                f'text-anchor="middle" fill="#374151">{b:.0f}b</text>'
            )

        legend_x = right_panel_x
        legend_y = top_y + chart_h + 36
        for idx, (method, pts) in enumerate(sorted(by_method.items())):
            pts_sorted = sorted(pts, key=lambda pair: pair[0])
            color = palette[idx % len(palette)]
            coords = []
            for b, rate in pts_sorted:
                px = right_panel_x + 24 + ((b - min_b) / span_b) * (right_panel_w - 48)
                py = top_y + chart_h - rate * chart_h
                coords.append(f"{px:.1f},{py:.1f}")
                svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{color}"/>')
            svg.append(
                f'<polyline points="{" ".join(coords)}" fill="none" '
                f'stroke="{color}" stroke-width="2"/>'
            )
            lx = legend_x + (idx % 3) * 112
            ly = legend_y + (idx // 3) * 16
            svg.append(f'<rect x="{lx}" y="{ly - 8}" width="10" height="4" fill="{color}"/>')
            svg.append(
                f'<text x="{lx + 14}" y="{ly - 3}" font-size="8.5" fill="#374151">'
                f"{html.escape(method)}</text>"
            )
    else:
        svg.append(
            f'<text x="{right_panel_x + right_panel_w / 2}" y="{top_y + chart_h / 2}" '
            'font-size="10" text-anchor="middle" fill="#9ca3af">No cliff data</text>'
        )

    svg.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def update_readme_markers(readme_path: Path, summary_md: str) -> bool:
    """Replace text between `<!-- results:start -->` and `<!-- results:end -->` in README.md."""
    if not readme_path.is_file():
        return False
    content = readme_path.read_text(encoding="utf-8")
    pattern = re.compile(
        re.escape(RESULTS_START_MARKER) + r".*?" + re.escape(RESULTS_END_MARKER),
        flags=re.DOTALL,
    )
    replacement = f"{RESULTS_START_MARKER}\n\n{summary_md.rstrip()}\n\n{RESULTS_END_MARKER}"
    if not pattern.search(content):
        return False
    updated = pattern.sub(replacement, content, count=1)
    readme_path.write_text(updated, encoding="utf-8")
    return True


def generate_reports(
    *,
    results_dir: Path,
    readme_path: Path | None = None,
    svg_path: Path | None = None,
) -> Path:
    """Generate RESULTS.md, optional SVG chart, and optional README marker update."""
    bench_records = _load_optional(results_dir / "benchmark.jsonl")
    cliff_records = _load_optional(results_dir / "cliff.jsonl")
    sens_records = _load_optional(results_dir / "sensitivity.jsonl")
    colab_dir = results_dir / "colab"
    colab_records: list[InferenceContractRecord] = []
    if colab_dir.is_dir():
        for jsonl_file in sorted(colab_dir.glob("*.jsonl")):
            colab_records.extend(read_records(jsonl_file))

    summary_md = build_summary_markdown(
        bench_records=bench_records,
        cliff_records=cliff_records,
        sens_records=sens_records,
        colab_records=colab_records,
    )

    results_md = results_dir / "RESULTS.md"
    results_dir.mkdir(parents=True, exist_ok=True)
    header = "# Experiment Results\n\n"
    if bench_records:
        hw = bench_records[0].hardware
        header += (
            f"Hardware snapshot: `{hw.chip_or_gpu}` ({hw.memory_gb:.1f} GB RAM, "
            f"device=`{hw.device}`, simulated=`{hw.is_simulated}`).\n\n"
        )
    results_md.write_text(header + summary_md, encoding="utf-8")

    if svg_path is not None:
        render_quant_cliff_svg(cliff_records, bench_records, svg_path)

    if readme_path is not None:
        update_readme_markers(readme_path, summary_md)

    return results_md
