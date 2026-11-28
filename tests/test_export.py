"""Round-trip and provenance tests for the exported hand field."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ruka.geometry import build, load
from ruka.geometry.export import export, load_grid

HANDS = Path(__file__).resolve().parents[1] / "hands"


@pytest.fixture(scope="module")
def built():
    spec = load(HANDS / "abstract_v1.yaml")
    return spec, build(spec)


def test_roundtrip_preserves_everything(built, tmp_path):
    spec, grid = built
    npz, manifest = export(grid, spec, tmp_path)

    again = load_grid(npz)
    assert np.array_equal(again.Z, grid.Z)
    assert np.array_equal(again.mask, grid.mask)
    assert again.resolution == grid.resolution
    assert again.domain.x == grid.domain.x
    assert again.domain.y == grid.domain.y

    meta = json.loads(manifest.read_text(encoding="utf-8"))
    assert meta["name"] == spec.name
    assert meta["grid"]["ny"] == grid.shape[0]
    assert meta["grid"]["nx"] == grid.shape[1]


def test_manifest_identifies_the_source(built, tmp_path):
    spec, grid = built
    _, manifest = export(grid, spec, tmp_path)
    meta = json.loads(manifest.read_text(encoding="utf-8"))

    assert meta["source"].endswith("abstract_v1.yaml")
    assert len(meta["source_sha256"]) == 64
    assert len(meta["data_sha256"]) == 64
    assert meta["source_sha256"] == __import__("hashlib").sha256(
        (HANDS / "abstract_v1.yaml").read_bytes()
    ).hexdigest()


def test_export_is_reproducible(built, tmp_path):
    spec, grid = built
    export(grid, spec, tmp_path / "a")
    export(grid, spec, tmp_path / "b")
    a = json.loads((tmp_path / "a" / "manifest.json").read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "b" / "manifest.json").read_text(encoding="utf-8"))
    assert a["data_sha256"] == b["data_sha256"]
    assert a["mask_sha256"] == b["mask_sha256"]
    assert a["statistics"] == b["statistics"]


def test_manifest_is_utf8_json(built, tmp_path):
    spec, grid = built
    _, manifest = export(grid, spec, tmp_path)
    text = manifest.read_text(encoding="utf-8")
    assert text.endswith("\n")
    json.loads(text)
