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
        for _name, (fy, half, _side) in fingers:
            if abs(y - fy) < 0.85 * half:
                return "koneček" if x > 140 else "bok prstu"
        # between two fingers: inside the span but in none of them
        span = [f[1][0] for f in fingers]
        if min(span) < y < max(span):
            return "meziprstí"
    if x > 130:
        return "koneček"
    return "bok prstu"


#: Labels ordered from the fingertip end of the hand back towards the wrist.
REGION_ORDER = ["koneček", "meziprstí", "bok prstu", "okraj dlaně", "zápěstí"]

REGION_COLOURS = ["#1f6fb2", "#d9534f", "#e08a1e", "#7a4fa3", "#2e8b57"]


def finger_of(y: float, fingers: list[tuple[str, tuple[float, float, float]]]) -> str | None:
    """Which finger an endpoint at this ``y`` belongs to, if any.

    The *nearest* finger wins, not the first one in the list.  Taking the first
    match pulls thumb endpoints into the little finger, because their spans
    overlap near the base of the thumb -- a bug that showed up as every thumb
    drop being labelled "little".
    """
    best: tuple[float, str] | None = None
    for name, (fy, half, _side) in fingers:
        distance = abs(y - fy)
        if distance < half + 3.0:
            if best is None or distance < best[0]:
                best = (distance, name)
    return None if best is None else best[1]


def finger_regions(
    ends: np.ndarray, spec, fingers: list[tuple[float, float, float]]
) -> np.ndarray:
    """Per-finger labels: which finger the drop ran off, or a coarse fallback.

    The coarse five-category classification is too blunt to show where the
    interesting uncertainty lives: two drops that end 75 mm apart can both be
    "the side of a finger" and the map then claims a certainty the data does not
    support.  Naming the finger fixes that, at the cost of often leaving a start
    with a genuinely split outcome -- which is the honest picture.
    """
    names = {f.name: f for f in spec.fingers}
    # A finger only exists where a finger physically is: an endpoint far behind
    # the knuckles is on the wrist, whatever its y happens to be.
    knuckle_x = min(f.root[0] for f in spec.fingers) - 15.0
    out = []
    for x, y in ends:
        name = finger_of(float(y), fingers) if float(x) >= knuckle_x else None
        if name is None:
            out.append(exit_region(float(x), float(y), fingers))
            continue
        finger = names[name]
        tip_reached = float(x) > finger.tip[0] - 0.6 * (
            finger.tip[0] - finger.root[0]
        )
        out.append(f"{name}: {'koneček' if tip_reached else 'bok'}")
    return np.array(out)


def finger_spans(spec) -> list[tuple[str, tuple[float, float, float]]]:
    """``(name, (y at the knuckle, half width, side))`` for every finger.

    Used by :func:`exit_region` so that the label of an endpoint follows the shape
    of the hand being simulated, not a hard-coded number.
    """
    out = []
    for f in spec.fingers:
        t = 0.15
        y = f.root[1] + t * (f.tip[1] - f.root[1])
        half = f.radius + t * (f.tip_radius - f.radius)
        side = 1.0 if f.root[1] > 0 else -1.0
        out.append((f.name, (y, half, side)))
    return out


def summarise_replicates(
    replicate_ends: list[np.ndarray],
    fingers: list[tuple[float, float, float]] | None = None,
    spec=None,
    granularity: str = "coarse",
) -> dict[str, np.ndarray]:
    """Turn per-start replicate endpoints into the numbers the map needs.

    Three quantities, each answering a different question:

    * ``spread``  -- how far apart the endpoints are, in mm.  Large means the
      start alone does not decide.
    * ``purity``  -- fraction of replicates that leave through the *most common*
      exit region.  1.0 means the fate is decided, 0.2 means it is a coin flip
      among five regions.
    * ``region``  -- the modal exit region, for colouring the map.
    """
    spread = np.zeros(len(replicate_ends))
    purity = np.zeros(len(replicate_ends))
    region = np.empty(len(replicate_ends), dtype=object)

    for k, ends in enumerate(replicate_ends):
        ends = np.atleast_2d(ends)
        spread[k] = float(np.hypot(np.std(ends[:, 0]), np.std(ends[:, 1])))

        if granularity == "finger" and spec is not None and fingers is not None:
            labels = list(finger_regions(ends, spec, fingers))
        else:
            labels = [exit_region(float(x), float(y), fingers) for x, y in ends]
        counts = {lab: labels.count(lab) for lab in set(labels)}
        best = max(counts, key=counts.get)
        region[k] = best
        purity[k] = counts[best] / len(labels)

    return {"spread": spread, "purity": purity, "region": region}


def render_basins(
    grid: Grid,
    starts: np.ndarray,
    regions: np.ndarray,
    path: str | Path,
    spreads: np.ndarray | None = None,
    purity: np.ndarray | None = None,
    fingers: list[tuple[float, float, float]] | None = None,
    title: str = "",
    dpi: int = 200,
    n_reps: int = 1,
) -> Path:
    """Catchment figure: where drops go, and how much that is decided.

    One panel when only single drops are available.  With replicates it grows to
    three: the modal exit region, the spread of endpoints, and the purity of the
    vote -- which is the panel that actually shows *where the fate is uncertain*.
    """
    path = Path(path)
    regions = np.asarray(regions, dtype=object)
    if regions.ndim == 2:
        # coordinates rather than labels were passed; derive the labels
        regions = np.array([exit_region(float(x), float(y), fingers) for x, y in regions])
    codes = np.array([REGION_ORDER.index(r) if r in REGION_ORDER else -1 for r in regions])

    cmap = ListedColormap(REGION_COLOURS)
    norm = BoundaryNorm(np.arange(-0.5, len(REGION_ORDER) + 0.5), cmap.N)

    panels = 1 + (spreads is not None) + (purity is not None)
    fig, axes = plt.subplots(1, panels, figsize=(5.6 * panels, 4.8),
                             constrained_layout=True, squeeze=False)
    backdrop = np.where(grid.mask, grid.Z, np.nan)
    extent = (grid.domain.x[0], grid.domain.x[1],
              grid.domain.y[0], grid.domain.y[1])

    def _base(ax):
        ax.imshow(backdrop, origin="lower", cmap="Greys", alpha=0.3,
                  interpolation="nearest", extent=extent)
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")

    ax = axes[0, 0]
    _base(ax)
    sc = ax.scatter(starts[:, 0], starts[:, 1], c=codes, cmap=cmap, norm=norm,
                    s=26, marker="s", linewidths=0)
    ax.set_title("kam kapka dojede")
    cb = fig.colorbar(sc, ax=ax, ticks=range(len(REGION_ORDER)), shrink=0.8)
    cb.ax.set_yticklabels(REGION_ORDER, fontsize=7)

    col = 1
    if spreads is not None:
        ax2 = axes[0, col]
        col += 1
        _base(ax2)
        sc2 = ax2.scatter(starts[:, 0], starts[:, 1], c=spreads, cmap="inferno",
                          s=26, marker="s", linewidths=0)
        ax2.set_title(f"rozptyl konců z {n_reps} replik")
        fig.colorbar(sc2, ax=ax2, label="směrodatná odchylka (mm)", shrink=0.8)

    if purity is not None:
        ax3 = axes[0, col]
        _base(ax3)
        # reversed scale: dark = decided, bright = uncertain
        sc3 = ax3.scatter(starts[:, 0], starts[:, 1], c=purity, cmap="RdYlGn",
                          vmin=0.0, vmax=1.0, s=26, marker="s", linewidths=0)
        ax3.set_title("jak je osud rozhodnutý")
        cb3 = fig.colorbar(sc3, ax=ax3, label="podíl nejčastějšího konce",
                           shrink=0.8)
        cb3.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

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
