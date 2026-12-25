"""Frozen cross-repo JSONL record contract (`inference-contract/v1`)."""

from __future__ import annotations

import os
import platform
import subprocess
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION: Literal["inference-contract/v1"] = "inference-contract/v1"
RepoName = Literal[
    "llm-quantization-lab",
    "llm-inference-benchmark",
    "llm-kv-cache-compression",
]
DeviceType = Literal["mps", "cpu", "cuda", "simulated"]
BackendType = Literal["pytorch", "ollama", "llama.cpp", "mlx-lm", "vllm", "fake"]


class HardwareInfo(BaseModel):
    """Hardware environment snapshot attached to every contract record."""

    model_config = ConfigDict(extra="forbid")

    device: DeviceType
    chip_or_gpu: str
    memory_gb: float = Field(gt=0.0)
    theoretical_bw_gbps: float = Field(gt=0.0)
    load_avg_1m: float = Field(ge=0.0)
    is_simulated: bool


class ModelInfo(BaseModel):
    """Model identity and nominal precision settings."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    params_m: float = Field(gt=0.0)
    weight_bits: float = Field(gt=0.0)
    kv_bits: float = Field(gt=0.0)
    backend: BackendType


class RunConfig(BaseModel):
    """Experiment configuration for a single contract record."""

    model_config = ConfigDict(extra="forbid")

    method: str = Field(min_length=1)
    calibration_source: str | None = None
    context_len: int = Field(gt=0)
    batch_size: int = Field(default=1, gt=0)
    seed: int = 42
    extra: dict[str, Any] = Field(default_factory=dict)


class QualityMetrics(BaseModel):
    """Task or layer-level quality evaluation metrics."""

    model_config = ConfigDict(extra="forbid")

    suite: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = Field(ge=0)
    perplexity: float | None = None
    json_valid_rate: float | None = None
    tool_arg_exact_rate: float | None = None
    needle_recall: float | None = None


class LatencyMetrics(BaseModel):
    """Serving or forward-pass latency and throughput metrics."""

    model_config = ConfigDict(extra="forbid")

    ttft_ms_p50: float | None = None
    ttft_ms_p95: float | None = None
    tpot_ms_p50: float | None = None
    tpot_ms_p95: float | None = None
    prefill_tok_s: float | None = None
    decode_tok_s: float | None = None
    goodput_rps: float | None = None


class MemoryMetrics(BaseModel):
    """Memory footprint and bandwidth metrics."""

    model_config = ConfigDict(extra="forbid")

    peak_ram_mb: float | None = None
    weights_mb: float | None = None
    kv_bytes_per_token: float | None = None
    achieved_bw_gbps: float | None = None
    bw_utilization_pct: float | None = None


class InferenceContractRecord(BaseModel):
    """Top-level `inference-contract/v1` record serialized one per JSONL line."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["inference-contract/v1"] = SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    repo: RepoName = "llm-quantization-lab"
    timestamp_utc: str
    hardware: HardwareInfo
    model: ModelInfo
    config: RunConfig
    quality: QualityMetrics | None = None
    latency: LatencyMetrics | None = None
    memory: MemoryMetrics | None = None

    @field_validator("timestamp_utc")
    @classmethod
    def _validate_iso8601(cls, value: str) -> str:
        normalized = value.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(f"timestamp_utc must be valid ISO-8601: {value!r}") from exc
        if parsed.tzinfo is None:
            raise ValueError(f"timestamp_utc must include timezone offset: {value!r}")
        return value


def utc_now_iso() -> str:
    """Return the current UTC time formatted as ISO-8601."""
    return datetime.now(UTC).isoformat()


def _detect_chip_and_memory() -> tuple[str, float, float]:
    system = platform.system()
    machine = platform.machine()
    chip = f"{system} {machine}".strip()
    memory_gb = 16.0
    bw_gbps = 100.0

    if system == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
            if out:
                chip = out
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            mem_bytes = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                ).strip()
            )
            memory_gb = round(mem_bytes / (1024**3), 2)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        chip_lower = chip.lower()
        if "m3 max" in chip_lower:
            bw_gbps = 400.0
        elif "m3 pro" in chip_lower:
            bw_gbps = 150.0
        elif "m3" in chip_lower:
            bw_gbps = 100.0
        elif "m2 max" in chip_lower:
            bw_gbps = 400.0
        elif "m2 pro" in chip_lower:
            bw_gbps = 200.0
        elif "m2" in chip_lower:
            bw_gbps = 100.0
        elif "m1" in chip_lower:
            bw_gbps = 68.25
    elif system == "Linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        kb = float(line.split()[1])
                        memory_gb = round(kb / (1024**2), 2)
                        break
        except (OSError, ValueError, IndexError):
            pass
        bw_gbps = 50.0

    return chip, max(memory_gb, 0.1), max(bw_gbps, 1.0)


def _detect_load_avg() -> float:
    try:
        return round(float(os.getloadavg()[0]), 3)
    except (OSError, AttributeError):
        return 0.0


def detect_hardware(
    *,
    device: DeviceType | None = None,
    is_simulated: bool = False,
) -> HardwareInfo:
    """Detect local hardware metadata for `inference-contract/v1` records."""
    chip, memory_gb, bw_gbps = _detect_chip_and_memory()
    resolved_device: DeviceType
    if device is not None:
        resolved_device = device
    elif is_simulated:
        resolved_device = "simulated"
    else:
        resolved_device = "cpu"
    return HardwareInfo(
        device=resolved_device,
        chip_or_gpu=chip,
        memory_gb=memory_gb,
        theoretical_bw_gbps=bw_gbps,
        load_avg_1m=_detect_load_avg(),
        is_simulated=is_simulated,
    )


def write_records(path: Path, records: Iterable[InferenceContractRecord]) -> int:
    """Write validated contract records to a JSONL file, replacing existing content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")
            count += 1
    return count


def append_record(path: Path, record: InferenceContractRecord) -> None:
    """Append a single validated contract record to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")


def read_records(path: Path) -> list[InferenceContractRecord]:
    """Read and strictly validate all `inference-contract/v1` records from a JSONL file."""
    records: list[InferenceContractRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                records.append(InferenceContractRecord.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid record at {path}:{line_no}: {exc}") from exc
    return records
