"""Smoke tests for the `llm-quant` CLI subcommands."""

from __future__ import annotations

from pathlib import Path

from llm_quant.cli import main
from llm_quant.contract import read_records
from llm_quant.export import load_exported_quant


def test_cli_demo_smoke(capsys: object) -> None:
    rc = main(["demo", "--bits", "4", "--seed", "42"])
    assert rc == 0


def test_cli_export_and_report_smoke(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    export_dir = tmp_path / "export"
    readme = tmp_path / "README.md"
    readme.write_text("# Lab\n<!-- results:start -->\nplaceholder\n<!-- results:end -->\n", "utf-8")
    svg = tmp_path / "quant_cliff.svg"

    assert main(["benchmark", "--bits", "4", "--output", str(results_dir / "benchmark.jsonl")]) == 0
    assert (
        main(
            [
                "export",
                "--method",
                "smoothquant",
                "--bits",
                "4",
                "--output-dir",
                str(export_dir),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "report",
                "--results-dir",
                str(results_dir),
                "--readme",
                str(readme),
                "--svg",
                str(svg),
            ]
        )
        == 0
    )

    records = read_records(results_dir / "benchmark.jsonl")
    assert len(records) >= 5
    loaded = load_exported_quant(export_dir)
    assert loaded.manifest.method == "smoothquant"
    assert (results_dir / "RESULTS.md").is_file()
    assert svg.is_file()
