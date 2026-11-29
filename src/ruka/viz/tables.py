"""Export plot-ready tables for R.

The Python side owns the simulation; R owns the figures.  The boundary between
them is a set of tidy CSV files under ``out/fig/<name>/data/`` plus a ``plot.R``
that knows how to draw them.  This module writes the data and the R script, so a
figure is always reproducible from the tables alone.

Why this split rather than drawing in matplotlib: the figures have to be good
enough to put in a report for Fráňa, and ggplot2 gets there in a fraction of the
code.  It also means the numbers behind any figure can be inspected in a
spreadsheet.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ruka.geometry.grid import Grid


def write_grid_csv(grid: Grid, path: str | Path) -> Path:
    """The height field as a long table: x, y, z, on_skin.

    Long rather than wide because ggplot2 wants long data, and because a wide
    table of 601 x 801 would be a megabyte with empty cells for the corners.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    js, iss = np.nonzero(grid.mask)
    x = grid.X[js, iss]
    y = grid.Y[js, iss]
    z = grid.Z[js, iss]

    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("x,y,z\n")
        for a, b, c in zip(x, y, z):
            fh.write(f"{a:.4f},{b:.4f},{c:.4f}\n")
    return path


def write_outline_csv(grid: Grid, path: str | Path) -> Path:
    """Silhouette as an ordered polygon, so R can draw the hand edge cleanly."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # marching-squares-free approach: corners of every mask pixel that touches
    # the outside.  Good enough for a 0.5 mm raster and needs no dependency.
    m = grid.mask
    edge = m & ~(
        np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    )
    js, iss = np.nonzero(edge)
    x = grid.X[js, iss]
    y = grid.Y[js, iss]
    # order by angle around the centroid, which is fine for a convex-ish blob
    # and adequate for the visual purpose
    cx, cy = x.mean(), y.mean()
    order = np.argsort(np.arctan2(y - cy, x - cx))

    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("x,y\n")
        for k in order:
            fh.write(f"{x[k]:.4f},{y[k]:.4f}\n")
    return path


def write_drops_csv(experiment, path: str | Path) -> Path:
    """One row per drop with every derived quantity the plots use."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    table = experiment.table()
    table["tortuosity"] = np.where(
        np.isfinite(table["tortuosity"]), table["tortuosity"], np.nan
    )
    keys = list(table)
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(keys) + "\n")
        for row in zip(*table.values()):
            fh.write(",".join(_fmt(v) for v in row) + "\n")
    return path


def write_paths_csv(traces, path: str | Path, max_traces: int | None = None) -> Path:
    """All trajectories in one long table: trace, step, x, y, z."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for k, t in enumerate(traces[:max_traces] if max_traces else traces):
        for step, ((x, y), z) in enumerate(zip(t.points, t.z)):
            rows.append(f"{k},{step},{x:.3f},{y:.3f},{z:.3f},{t.reason.value}")

    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("trace,step,x,y,z,exit\n")
        fh.write("\n".join(rows))
        fh.write("\n")
    return path


def write_basin_csv(
    starts: np.ndarray,
    stats: dict[str, np.ndarray],
    path: str | Path,
) -> Path:
    """One row per start: position, modal region, spread, purity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("x,y,region,spread,purity\n")
        for k in range(len(starts)):
            fh.write(
                f"{starts[k, 0]:.3f},{starts[k, 1]:.3f},{stats['region'][k]},"
                f"{stats['spread'][k]:.4f},{stats['purity'][k]:.4f}\n"
            )
    return path


def _fmt(value) -> str:
    if isinstance(value, (float, np.floating)):
        return "" if not np.isfinite(value) else f"{value:.5f}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def write_meta(data_dir: Path, **meta) -> Path:
    """Small key-value file the R script reads for titles and labels."""
    path = data_dir / "meta.json"
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def write_section_csv(grid, at_x: float, path: str | Path) -> Path:
    """A cross-section across the hand at ``at_x``, for a profile figure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    i = int(np.argmin(np.abs(grid.xs - at_x)))
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("y,z\n")
        for j in range(grid.shape[0]):
            if grid.mask[j, i]:
                fh.write(f"{grid.ys[j]:.4f},{grid.Z[j, i]:.4f}\n")
    return path


def write_trace_reasons(traces, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("trace,reason\n")
        for k, t in enumerate(traces):
            fh.write(f"{k},{t.reason.value}\n")
    return path


def write_comparison_csv(table: dict[str, np.ndarray], path: str | Path) -> Path:
    """The per-start comparison table, one row per start, in long-ish form."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(table)
    models = sorted({k.split("_")[-1] for k in keys
                     if k.startswith("end_x_")})
    rows = []
    for k, model in enumerate(models):
        n = len(table[f"end_x_{model}"])
        for idx in range(n):
            rows.append(
                f"{idx},{model},{table[f'end_x_{model}'][idx]:.4f},"
                f"{table[f'end_y_{model}'][idx]:.4f},"
                f"{table[f'length_{model}'][idx]:.4f},"
                f"{table[f'steps_{model}'][idx]},{table[f'reason_{model}'][idx]},"
                f"{table[f'region_{model}'][idx]}"
            )
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("start,model,end_x,end_y,length_mm,steps,reason,region\n")
        fh.write("\n".join(rows))
        fh.write("\n")
    return path


def write_starts_csv(starts: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("start,x,y\n")
        for k, (x, y) in enumerate(starts):
            fh.write(f"{k},{x:.3f},{y:.3f}\n")
    return path
