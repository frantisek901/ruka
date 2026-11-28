"""Save a built hand to disk, together with a manifest that identifies it.

Every figure and every simulation result must be traceable back to the exact
hand it came from.  The manifest carries the hash of the height field and of the
source YAML, so two runs can be compared without storing the whole grid twice.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ruka.geometry.grid import Grid
from ruka.geometry.spec import HandSpec


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_hash(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def export(grid: Grid, spec: HandSpec, out_dir: str | Path) -> tuple[Path, Path]:
    """Write ``hand.npz`` and ``manifest.json`` into ``out_dir``.

    Returns the two paths.  The manifest is plain JSON so that a human (or an LLM)
    can read it without loading numpy.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / "hand.npz"
    # np.savez writes a zip; byte-stability across runs is not guaranteed by the
    # format, so the hash of the array data is what goes into the manifest.
    np.savez_compressed(
        npz_path,
        X=grid.X,
        Y=grid.Y,
        Z=grid.Z,
        mask=grid.mask,
        resolution=grid.resolution,
    )

    manifest = {
        "schema": "ruka/hand-field@1",
        "name": spec.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": str(spec.source) if spec.source else None,
        "source_sha256": _file_hash(spec.source) if spec.source else None,
        "grid": {
            "ny": int(grid.shape[0]),
            "nx": int(grid.shape[1]),
            "resolution_mm": grid.resolution,
            "x": list(spec.domain.x),
            "y": list(spec.domain.y),
        },
        "data_sha256": _sha256_bytes(grid.Z.tobytes()),
        "mask_sha256": _sha256_bytes(grid.mask.tobytes()),
        "statistics": {
            "area_mm2": round(grid.area_mm2, 1),
            "z_max_mm": round(float(grid.Z.max()), 3),
            "mask_fraction": round(float(grid.mask.mean()), 6),
        },
        "orientation": {
            "tilt_deg": spec.orientation.tilt_deg,
            "roll_deg": spec.orientation.roll_deg,
            "yaw_deg": spec.orientation.yaw_deg,
        },
        "gravity_unit": [round(v, 6) for v in grid.gravity(spec.orientation)],
        "fingers": spec.finger_names,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return npz_path, manifest_path


def load_grid(path: str | Path) -> Grid:
    """Read back a grid written by :func:`export`."""
    from ruka.geometry.spec import Domain

    path = Path(path)
    data = np.load(path)
    resolution = float(data["resolution"])
    X = data["X"]
    Y = data["Y"]
    domain = Domain(
        x=(float(X[0, 0]), float(X[0, -1])),
        y=(float(Y[0, 0]), float(Y[-1, 0])),
        resolution=resolution,
    )
    return Grid(domain=domain, X=X, Y=Y, Z=data["Z"], mask=data["mask"].astype(bool))
