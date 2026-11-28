"""Draw the paths of many drops over the hand."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from ruka.geometry.grid import Grid
from ruka.flow.l0 import DropTrace


def _base_axes(grid: Grid, figsize=(9.0, 4.6)):
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    z = np.where(grid.mask, grid.Z, np.nan)
    ax.imshow(
        z,
        origin="lower",
        extent=(
            grid.domain.x[0] - 0.5 * grid.resolution,
            grid.domain.x[1] + 0.5 * grid.resolution,
            grid.domain.y[0] - 0.5 * grid.resolution,
            grid.domain.y[1] + 0.5 * grid.resolution,
        ),
        cmap="Greys",
        alpha=0.35,
        interpolation="nearest",
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    return fig, ax


def render_paths(
    grid: Grid,
    traces: list[DropTrace],
    path: str | Path,
    title: str = "",
    dpi: int = 200,
) -> Path:
    """All paths on one figure, coloured by exit reason."""
    path = Path(path)
    fig, ax = _base_axes(grid)

    colours = {"edge": "#1f6fb2", "stuck": "#c1272d", "max_steps": "#8a8a8a",
               "no_skin": "#cccccc"}
    by_reason: dict[str, list] = {}
    for t in traces:
        by_reason.setdefault(t.reason.value, []).append(t.points)

    for reason, segs in by_reason.items():
        lc = LineCollection(segs, colors=colours.get(reason, "k"),
                            linewidths=0.35, alpha=0.35)
        ax.add_collection(lc)
        ax.plot([], [], color=colours.get(reason, "k"), label=f"{reason} ({len(segs)})")

    ends = np.array([t.end for t in traces])
    ax.scatter(ends[:, 0], ends[:, 1], s=4, c="k", alpha=0.4, linewidths=0)
    starts = np.array([t.start for t in traces])
    ax.scatter(starts[:, 0], starts[:, 1], s=12, c="#f0a000", marker="o",
               edgecolors="k", linewidths=0.3, zorder=5, label="start")

    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
    ax.set_title(title or f"{len(traces)} kapek")
    ax.set_xlim(grid.domain.x)
    ax.set_ylim(grid.domain.y)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
