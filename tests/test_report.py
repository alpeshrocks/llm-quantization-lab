"""Tests for report generation handling partial and complete results."""

from __future__ import annotations

from pathlib import Path

from llm_quant.contract import (
    InferenceContractRecord,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    detect_hardware,
    utc_now_iso,
    write_records,
)
from llm_quant.report import generate_reports


def test_generate_reports_handles_partial_and_updates_readme(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    readme = tmp_path / "README.md"
    readme.write_text("# Demo\n\n<!-- results:start -->\nold\n<!-- results:end -->\n", "utf-8")
    svg = tmp_path / "docs" / "quant_cliff.svg"

    rec = InferenceContractRecord(
        run_id="bench-1",
        timestamp_utc=utc_now_iso(),
        hardware=detect_hardware(is_simulated=True),
        model=ModelInfo(
            name="synthetic",
            params_m=0.016,
            weight_bits=4.0,
            kv_bits=16.0,
            backend="pytorch",
        ),
        config=RunConfig(
            method="gptq",
            calibration_source="synthetic_outlier",
            context_len=64,
            extra={"granularity": "per_group", "effective_bpw": 4.25},
        ),
        quality=QualityMetrics(
            suite="synthetic-outlier-mse/v1",
            metric="output_mse",
            value=0.012345,
            n=64,
        ),
    )
    write_records(results_dir / "benchmark.jsonl", [rec])

    out_md = generate_reports(results_dir=results_dir, readme_path=readme, svg_path=svg)
    assert out_md.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert "0.012345" in md_text
    assert "Not yet run (Colab Pro GPU)" in md_text
    assert "No cliff records found" in md_text

    readme_text = readme.read_text(encoding="utf-8")
    assert "0.012345" in readme_text
    assert "old" not in readme_text

    assert svg.is_file()
    assert "<svg" in svg.read_text(encoding="utf-8")
