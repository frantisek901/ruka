"""Saving and loading experiment results.

A result on disk has to answer "which hand, which hairs, which parameters, which
code" without anyone remembering.  So each experiment directory holds

* ``drops.csv``     -- the summary table, one row per drop,
* ``meta.json``     -- name, parameters, hand and hair hashes, seeds,
* ``paths.npz``     -- the full trajectories, so a figure can be redrawn later.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ruka.experiment.run import Experiment
from ruka.flow.l0 import DropTrace, ExitReason
from ruka.hair.field import HairField


def _jsonable_params(params) -> dict:
    """Flatten a params dataclass into JSON, one level deep.

    Nested dataclasses (L1 keeps its drop in ``DropSpec``) are flattened so the
    manifest stays readable and no field is silently dropped.
    """
    out: dict = {}
    for key, value in vars(params).items():
        if hasattr(value, "__dict__"):
            for inner_key, inner in vars(value).items():
                out[f"{key}.{inner_key}"] = inner
        elif isinstance(value, (bool, int, float, str)) or value is None:
            out[key] = value
        else:
            out[key] = repr(value)
    return out


def _hash_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _hair_hash(hairs: HairField | None) -> str | None:
    if hairs is None:
        return None
    joined = np.column_stack([hairs.x, hairs.y, hairs.angle, hairs.length, hairs.diameter])
    return _hash_array(joined)


def save_experiment(experiment: Experiment, out_root: str | Path) -> Path:
    """Write one experiment to ``out_root/<name>/`` and return the directory."""
    if not experiment.traces:
        raise RuntimeError("nelze uložit experiment, který neběžel")
    out = Path(out_root) / experiment.name
    out.mkdir(parents=True, exist_ok=True)

    table = experiment.table()
    csv_path = out / "drops.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(table.keys()))
        for row in zip(*table.values()):
            writer.writerow(row)

    # trajectories as one ragged array plus an index
    lengths = np.array([len(t.points) for t in experiment.traces])
    all_points = np.concatenate([t.points for t in experiment.traces], axis=0)
    all_z = np.concatenate([t.z for t in experiment.traces])
    np.savez_compressed(
        out / "paths.npz",
        points=all_points,
        z=all_z,
        lengths=lengths,
        reasons=np.array([t.reason.value for t in experiment.traces]),
    )

    meta = {
        "schema": "ruka/experiment@1",
        "name": experiment.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": experiment.notes,
        "seed": experiment.seed,
        "n_drops": len(experiment.traces),
        # Parameters are whatever the model has.  Hard-coding L0's field names
        # here made every L1 run crash on save, which is what happens when the
        # storage layer knows more about a model than it should.
        "model": type(experiment.params).__name__,
        "params": _jsonable_params(experiment.params),
        "gravity": list(experiment.gravity),
        "hand": {
            "z_sha256": _hash_array(experiment.grid.Z),
            "resolution_mm": experiment.grid.resolution,
        },
        "hairs": {
            "count": 0 if experiment.hairs is None else len(experiment.hairs),
            "sha256": _hair_hash(experiment.hairs),
        },
        "summary": experiment.summary(),
    }
    (out / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def load_experiment(path: str | Path) -> dict:
    """Read back the meta and the drop table of a saved experiment."""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))

    rows: list[dict] = []
    with (path / "drops.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    meta["drops"] = rows
    return meta


def load_traces(path: str | Path) -> list[DropTrace]:
    """Reconstruct the full trajectories of a saved experiment."""
    data = np.load(Path(path) / "paths.npz")
    points = data["points"]
    z = data["z"]
    lengths = data["lengths"]
    reasons = data["reasons"]

    out = []
    start = 0
    for n, reason in zip(lengths, reasons):
        p = points[start:start + n]
        zz = z[start:start + n]
        start += n
        out.append(
            DropTrace(points=p, z=zz, reason=ExitReason(str(reason)), steps=n - 1)
        )
    return out


def list_experiments(out_root: str | Path) -> list[dict]:
    """Every experiment under ``out_root``, newest last."""
    root = Path(out_root)
    if not root.exists():
        return []
    found = []
    for d in sorted(root.iterdir()):
        meta_path = d / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            found.append(
                {
                    "name": meta.get("name", d.name),
                    "path": d,
                    "n_drops": meta.get("n_drops"),
                    "created_utc": meta.get("created_utc"),
                }
            )
    return found
