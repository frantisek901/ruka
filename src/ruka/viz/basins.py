"""The catchment map: for every starting point, where does a drop end up?

This is the figure the project is really about.  Two panels:

* **where it ends** -- each start coloured by which part of the hand it reaches,
* **how uncertain that is** -- how much the endpoint varies across replicates
  from the same start.  Bright means the start decides; dark means the shape
  decides and the noise is irrelevant.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm

from ruka.geometry.grid import Grid


def exit_region(
    x: float,
    y: float,
    fingers: list[tuple[float, float, float]] | None = None,
) -> str:
    """Coarse label for where a drop left the hand.

    Categories that matter to a person watching a real drop: it ran off a
    fingertip, out of the gap between two fingers, down the side of a finger,
    off the outer edge of the palm, or back towards the wrist.

    ``fingers`` is a list of ``(y_at_edge, half_width, side)`` for the fingers the
    hand has, so the gap category is decided from the actual anatomy rather than
    from a fixed y threshold.
    """
    if x < 5:
        return "zápěstí"
    if abs(y) > 42:
        return "okraj dlaně"
    if fingers:
        for fy, half, _side in fingers:
            if abs(y - fy) < 0.85 * half:
                return "koneček" if x > 140 else "bok prstu"
        # between two fingers: inside the span but in none of them
        span = [f[0] for f in fingers]
        if min(span) < y < max(span):
            return "meziprstí"
    if x > 130:
        return "koneček"
    return "bok prstu"


REGION_ORDER = ["koneček", "meziprstí", "bok prstu", "okraj dlaně", "zápěstí"]

REGION_COLOURS = ["#1f6fb2", "#d9534f", "#e08a1e", "#7a4fa3", "#2e8b57"]


def finger_spans(spec) -> list[tuple[float, float, float]]:
    """``(y at the knuckle, half width, side)`` for every finger of a hand.

    Used by :func:`exit_region` so that the label of an endpoint follows the shape
    of the hand being simulated, not a hard-coded number.
    """
    out = []
    for f in spec.fingers:
        # y at the knuckle end, and the half width there
        t = 0.15
        y = f.root[1] + t * (f.tip[1] - f.root[1])
        half = f.radius + t * (f.tip_radius - f.radius)
        side = 1.0 if f.root[1] > 0 else -1.0
        out.append((y, half, side))
    return out


def render_basins(
    grid: Grid,
    starts: np.ndarray,
    ends: np.ndarray,
    path: str | Path,
    spreads: np.ndarray | None = None,
    fingers: list[tuple[float, float, float]] | None = None,
    title: str = "",
    dpi: int = 200,
) -> Path:
    """Two-panel catchment figure."""
    path = Path(path)
    regions = np.array([exit_region(float(x), float(y), fingers) for x, y in ends])
    codes = np.array([REGION_ORDER.index(r) if r in REGION_ORDER else -1 for r in regions])

    cmap = ListedColormap(REGION_COLOURS)
    norm = BoundaryNorm(np.arange(-0.5, len(REGION_ORDER) + 0.5), cmap.N)

    has_spread = spreads is not None
    ncols = 2 if has_spread else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.8),
                             constrained_layout=True, squeeze=False)

    ax = axes[0, 0]
    z = np.where(grid.mask, grid.Z, np.nan)
    ax.imshow(z, origin="lower", cmap="Greys", alpha=0.3, interpolation="nearest",
              extent=(grid.domain.x[0], grid.domain.x[1],
                      grid.domain.y[0], grid.domain.y[1]))
    sc = ax.scatter(starts[:, 0], starts[:, 1], c=codes, cmap=cmap, norm=norm,
                    s=26, marker="s", linewidths=0)
    ax.set_aspect("equal")
    ax.set_title("kam kapka dojede")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    cb = fig.colorbar(sc, ax=ax, ticks=range(len(REGION_ORDER)), shrink=0.8)
    cb.ax.set_yticklabels(REGION_ORDER, fontsize=7)

    if has_spread:
        ax2 = axes[0, 1]
        ax2.imshow(z, origin="lower", cmap="Greys", alpha=0.3, interpolation="nearest",
                   extent=(grid.domain.x[0], grid.domain.x[1],
                           grid.domain.y[0], grid.domain.y[1]))
        s = ax2.scatter(starts[:, 0], starts[:, 1], c=spreads, cmap="inferno",
                        s=26, marker="s", linewidths=0)
        ax2.set_aspect("equal")
        ax2.set_title("jak moc rozhoduje start")
        ax2.set_xlabel("x (mm)")
        fig.colorbar(s, ax=ax2, label="rozptyl konců (mm)", shrink=0.8)

    fig.suptitle(title or "mapa povodí")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def render_spread_map(
    grid: Grid,
    starts: np.ndarray,
    traces_per_start: list[list],
    path: str | Path,
    title: str = "",
    dpi: int = 200,
) -> Path:
    """Spread of endpoints per start, as a single panel."""
    path = Path(path)
    spreads = np.array([
        float(np.hypot(np.std([t.end[0] for t in group]),
                       np.std([t.end[1] for t in group])))
        for group in traces_per_start
    ])

    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    z = np.where(grid.mask, grid.Z, np.nan)
    ax.imshow(z, origin="lower", cmap="Greys", alpha=0.35, interpolation="nearest",
              extent=(grid.domain.x[0], grid.domain.x[1],
                      grid.domain.y[0], grid.domain.y[1]))
    sc = ax.scatter(starts[:, 0], starts[:, 1], c=spreads, cmap="inferno",
                    s=40, marker="s", linewidths=0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    fig.colorbar(sc, ax=ax, label="rozptyl konců (mm)")
    ax.set_title(title or "kde je osud kapky nejistý")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
