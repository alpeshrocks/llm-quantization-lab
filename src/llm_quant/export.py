"""Frozen cross-repo quantized weight export format (`quant-export/v1`)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

EXPORT_SCHEMA_VERSION: Literal["quant-export/v1"] = "quant-export/v1"
MANIFEST_FILENAME = "manifest.json"
WEIGHTS_FILENAME = "weights.npz"
ALLOWED_ARRAY_DTYPES = (np.dtype("float32"), np.dtype("int8"))


class ExportLayerSpec(BaseModel):
    """Per-layer metadata entry stored inside `manifest.json`."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    shape: list[int]
    scale_key: str = Field(min_length=1)
    smooth_key: str | None = None
    weight_key: str = Field(min_length=1)
    zero_key: str | None = None
    mse: float

    @field_validator("shape")
    @classmethod
    def _validate_shape(cls, value: list[int]) -> list[int]:
        if len(value) != 2 or any(dim <= 0 for dim in value):
            raise ValueError(f"layer shape must be [out_features, in_features] > 0, got {value}")
        return value

    @field_validator("mse")
    @classmethod
    def _validate_mse(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"layer mse must be finite and non-negative, got {value}")
        return float(value)


class ExportManifest(BaseModel):
    """Top-level `quant-export/v1` manifest."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["quant-export/v1"] = EXPORT_SCHEMA_VERSION
    method: str = Field(min_length=1)
    bits: int = Field(gt=0, le=16)
    group_size: int = Field(gt=0)
    source_model: str = Field(min_length=1)
    layers: list[ExportLayerSpec]

    @field_validator("layers")
    @classmethod
    def _validate_layers_non_empty(cls, value: list[ExportLayerSpec]) -> list[ExportLayerSpec]:
        if not value:
            raise ValueError("manifest layers must not be empty")
        names = [layer.name for layer in value]
        if len(names) != len(set(names)):
            raise ValueError("manifest layer names must be unique")
        return value


@dataclass(frozen=True)
class QuantizedLayerPayload:
    """In-memory payload for a single exported quantized linear layer."""

    name: str
    weight: np.ndarray[Any, Any]
    scale: np.ndarray[Any, Any]
    mse: float
    smooth: np.ndarray[Any, Any] | None = None
    zero: np.ndarray[Any, Any] | None = None


@dataclass(frozen=True)
class LoadedExport:
    """Validated `quant-export/v1` directory loaded back into memory."""

    manifest: ExportManifest
    arrays: dict[str, np.ndarray[Any, Any]]


def _sanitize_key(name: str) -> str:
    return name.replace(".", "__").replace("/", "__")


def _validate_array(key: str, array: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    if array.dtype not in ALLOWED_ARRAY_DTYPES:
        raise ValueError(f"Array {key!r} must have dtype float32 or int8, got {array.dtype}")
    if np.issubdtype(array.dtype, np.floating) and not np.all(np.isfinite(array)):
        raise ValueError(f"Array {key!r} contains non-finite values")
    return array


def export_quantized(
    output_dir: Path,
    *,
    method: str,
    bits: int,
    group_size: int,
    source_model: str,
    layers: Sequence[QuantizedLayerPayload],
) -> ExportManifest:
    """Write a validated `quant-export/v1` directory containing manifest.json and weights.npz."""
    if not layers:
        raise ValueError("Cannot export zero layers")

    output_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray[Any, Any]] = {}
    specs: list[ExportLayerSpec] = []

    for payload in layers:
        if payload.weight.ndim != 2:
            raise ValueError(
                f"Layer {payload.name!r} weight must be 2D [out, in], got {payload.weight.shape}"
            )
        w_arr = np.asarray(payload.weight)
        if w_arr.dtype != np.int8:
            w_arr = w_arr.astype(np.float32)
        _validate_array(f"{payload.name}.weight", w_arr)

        s_arr = np.asarray(payload.scale, dtype=np.float32)
        _validate_array(f"{payload.name}.scale", s_arr)

        prefix = _sanitize_key(payload.name)
        weight_key = f"{prefix}__weight"
        scale_key = f"{prefix}__scale"
        arrays[weight_key] = w_arr
        arrays[scale_key] = s_arr

        smooth_key: str | None = None
        if payload.smooth is not None:
            smooth_arr = np.asarray(payload.smooth, dtype=np.float32)
            _validate_array(f"{payload.name}.smooth", smooth_arr)
            if smooth_arr.ndim != 1 or smooth_arr.shape[0] != w_arr.shape[1]:
                raise ValueError(
                    f"Layer {payload.name!r} smooth shape {smooth_arr.shape} must match "
                    f"in_features ({w_arr.shape[1]},)"
                )
            smooth_key = f"{prefix}__smooth"
            arrays[smooth_key] = smooth_arr

        zero_key: str | None = None
        if payload.zero is not None:
            zero_arr = np.asarray(payload.zero, dtype=np.float32)
            _validate_array(f"{payload.name}.zero", zero_arr)
            zero_key = f"{prefix}__zero"
            arrays[zero_key] = zero_arr

        specs.append(
            ExportLayerSpec(
                name=payload.name,
                shape=[int(w_arr.shape[0]), int(w_arr.shape[1])],
                scale_key=scale_key,
                smooth_key=smooth_key,
                weight_key=weight_key,
                zero_key=zero_key,
                mse=float(payload.mse),
            )
        )

    manifest = ExportManifest(
        method=method,
        bits=bits,
        group_size=group_size,
        source_model=source_model,
        layers=specs,
    )

    manifest_path = output_dir / MANIFEST_FILENAME
    weights_path = output_dir / WEIGHTS_FILENAME
    manifest_path.write_text(
        json.dumps(manifest.model_dump(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    np.savez(weights_path, **arrays)  # type: ignore[arg-type]
    return manifest


def load_exported_quant(export_dir: Path) -> LoadedExport:
    """Load and strictly validate a `quant-export/v1` export directory."""
    if not export_dir.is_dir():
        raise FileNotFoundError(f"Export directory does not exist: {export_dir}")

    manifest_path = export_dir / MANIFEST_FILENAME
    weights_path = export_dir / WEIGHTS_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest file: {manifest_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights archive: {weights_path}")

    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = ExportManifest.model_validate(raw_manifest)

    arrays: dict[str, np.ndarray[Any, Any]] = {}
    with np.load(weights_path, allow_pickle=False) as archive:
        for key in archive.files:
            arrays[key] = _validate_array(key, np.asarray(archive[key]))

    for layer in manifest.layers:
        if layer.weight_key not in arrays:
            raise ValueError(f"Missing weight_key {layer.weight_key!r} for layer {layer.name!r}")
        if layer.scale_key not in arrays:
            raise ValueError(f"Missing scale_key {layer.scale_key!r} for layer {layer.name!r}")
        weight_arr = arrays[layer.weight_key]
        if list(weight_arr.shape) != layer.shape:
            raise ValueError(
                f"Layer {layer.name!r} weight shape {list(weight_arr.shape)} "
                f"does not match manifest shape {layer.shape}"
            )
        if layer.smooth_key is not None:
            if layer.smooth_key not in arrays:
                raise ValueError(
                    f"Missing smooth_key {layer.smooth_key!r} for layer {layer.name!r}"
                )
            smooth_arr = arrays[layer.smooth_key]
            if smooth_arr.ndim != 1 or smooth_arr.shape[0] != layer.shape[1]:
                raise ValueError(
                    f"Layer {layer.name!r} smooth shape {smooth_arr.shape} does not match "
                    f"in_features ({layer.shape[1]},)"
                )
        if layer.zero_key is not None and layer.zero_key not in arrays:
            raise ValueError(f"Missing zero_key {layer.zero_key!r} for layer {layer.name!r}")

    return LoadedExport(manifest=manifest, arrays=arrays)
