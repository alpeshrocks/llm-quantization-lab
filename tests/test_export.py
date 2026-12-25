"""Tests for `quant-export/v1` export/load round-trip and validation errors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from llm_quant.export import (
    EXPORT_SCHEMA_VERSION,
    MANIFEST_FILENAME,
    WEIGHTS_FILENAME,
    QuantizedLayerPayload,
    export_quantized,
    load_exported_quant,
)


def _sample_layers() -> list[QuantizedLayerPayload]:
    rng = np.random.default_rng(7)
    return [
        QuantizedLayerPayload(
            name="blocks.0.attn.q_proj",
            weight=rng.standard_normal((16, 32)).astype(np.float32),
            scale=np.abs(rng.standard_normal((16, 1))).astype(np.float32) + 0.01,
            smooth=np.abs(rng.standard_normal((32,))).astype(np.float32) + 0.1,
            zero=np.zeros((16, 1), dtype=np.float32),
            mse=0.0123,
        ),
        QuantizedLayerPayload(
            name="blocks.0.mlp.down_proj",
            weight=rng.integers(-7, 8, size=(16, 32), dtype=np.int8),
            scale=np.full((16,), 0.05, dtype=np.float32),
            mse=0.0456,
        ),
    ]


def test_export_and_load_round_trip(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp"
    manifest = export_quantized(
        out_dir,
        method="smoothquant",
        bits=4,
        group_size=32,
        source_model="tiny-outlier-lm",
        layers=_sample_layers(),
    )
    assert manifest.schema_version == EXPORT_SCHEMA_VERSION
    assert (out_dir / MANIFEST_FILENAME).is_file()
    assert (out_dir / WEIGHTS_FILENAME).is_file()

    loaded = load_exported_quant(out_dir)
    assert loaded.manifest == manifest
    assert len(loaded.manifest.layers) == 2
    l0 = loaded.manifest.layers[0]
    assert l0.smooth_key is not None
    assert l0.zero_key is not None
    assert loaded.arrays[l0.weight_key].dtype == np.float32
    assert loaded.arrays[l0.smooth_key].shape == (32,)
    l1 = loaded.manifest.layers[1]
    assert loaded.arrays[l1.weight_key].dtype == np.int8


def test_export_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="zero layers"):
        export_quantized(
            tmp_path / "empty",
            method="rtn",
            bits=4,
            group_size=64,
            source_model="m",
            layers=[],
        )

    bad_smooth = QuantizedLayerPayload(
        name="layer0",
        weight=np.zeros((8, 16), dtype=np.float32),
        scale=np.ones((8, 1), dtype=np.float32),
        smooth=np.ones((4,), dtype=np.float32),
        mse=0.0,
    )
    with pytest.raises(ValueError, match="smooth shape"):
        export_quantized(
            tmp_path / "bad_smooth",
            method="awq",
            bits=4,
            group_size=16,
            source_model="m",
            layers=[bad_smooth],
        )


def test_load_validation_rejects_corrupt_manifest_and_missing_keys(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp"
    export_quantized(
        out_dir,
        method="rtn",
        bits=4,
        group_size=32,
        source_model="tiny",
        layers=_sample_layers()[:1],
    )

    manifest_path = out_dir / MANIFEST_FILENAME
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["schema_version"] = "quant-export/v99"
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_exported_quant(out_dir)

    data["schema_version"] = EXPORT_SCHEMA_VERSION
    data["layers"][0]["weight_key"] = "missing_key"
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing weight_key"):
        load_exported_quant(out_dir)

    with pytest.raises(FileNotFoundError):
        load_exported_quant(tmp_path / "nonexistent")
