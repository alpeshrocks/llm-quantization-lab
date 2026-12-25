"""Tests for `inference-contract/v1` schema validation and JSONL round-trip."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_quant.contract import (
    SCHEMA_VERSION,
    HardwareInfo,
    InferenceContractRecord,
    LatencyMetrics,
    MemoryMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    append_record,
    detect_hardware,
    read_records,
    utc_now_iso,
    write_records,
)


def _sample_record(*, run_id: str = "r1") -> InferenceContractRecord:
    return InferenceContractRecord(
        run_id=run_id,
        timestamp_utc=utc_now_iso(),
        hardware=HardwareInfo(
            device="cpu",
            chip_or_gpu="test-chip",
            memory_gb=16.0,
            theoretical_bw_gbps=100.0,
            load_avg_1m=0.5,
            is_simulated=True,
        ),
        model=ModelInfo(
            name="tiny-outlier-lm",
            params_m=1.2,
            weight_bits=4.0,
            kv_bits=16.0,
            backend="pytorch",
        ),
        config=RunConfig(
            method="gptq",
            calibration_source="outlier",
            context_len=64,
            batch_size=2,
            seed=42,
            extra={"group_size": 64},
        ),
        quality=QualityMetrics(
            suite="cliff-suite/v1",
            metric="tool_arg_exact_rate",
            value=0.92,
            ci_low=0.81,
            ci_high=0.98,
            n=12,
            perplexity=1.42,
            json_valid_rate=0.95,
            tool_arg_exact_rate=0.92,
            needle_recall=0.90,
        ),
        latency=LatencyMetrics(
            ttft_ms_p50=12.0,
            ttft_ms_p95=18.0,
            tpot_ms_p50=2.0,
            tpot_ms_p95=3.0,
            prefill_tok_s=1000.0,
            decode_tok_s=500.0,
            goodput_rps=10.0,
        ),
        memory=MemoryMetrics(
            peak_ram_mb=128.0,
            weights_mb=0.6,
            kv_bytes_per_token=512.0,
            achieved_bw_gbps=40.0,
            bw_utilization_pct=40.0,
        ),
    )


def test_contract_round_trip_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    rec1 = _sample_record(run_id="r1")
    rec2 = _sample_record(run_id="r2")
    assert write_records(path, [rec1]) == 1
    append_record(path, rec2)

    loaded = read_records(path)
    assert len(loaded) == 2
    assert loaded[0].schema_version == SCHEMA_VERSION
    assert loaded[0].repo == "llm-quantization-lab"
    assert loaded[0].run_id == "r1"
    assert loaded[1].run_id == "r2"
    assert loaded[0] == rec1


def test_contract_rejects_bad_schema_and_extra_fields() -> None:
    payload = _sample_record().model_dump()
    payload["schema_version"] = "inference-contract/v2"
    with pytest.raises(ValidationError):
        InferenceContractRecord.model_validate(payload)

    payload_extra = _sample_record().model_dump()
    payload_extra["unexpected_field"] = 123
    with pytest.raises(ValidationError):
        InferenceContractRecord.model_validate(payload_extra)


def test_contract_rejects_naive_timestamp() -> None:
    payload = _sample_record().model_dump()
    payload["timestamp_utc"] = "2026-01-01T12:00:00"
    with pytest.raises(ValidationError):
        InferenceContractRecord.model_validate(payload)


def test_read_records_raises_on_corrupt_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"schema_version": "wrong"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid record"):
        read_records(path)


def test_detect_hardware_returns_valid_info() -> None:
    hw = detect_hardware(is_simulated=True)
    assert hw.device == "simulated"
    assert hw.is_simulated is True
    assert hw.memory_gb > 0
    assert hw.theoretical_bw_gbps > 0
