"""Plan view of the hand: height shown as colour, shaded like a relief map."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, Normalize

from ruka.geometry.grid import Grid
from ruka.geometry.spec import HandSpec


def _add_gravity_arrow(ax, spec: HandSpec, grid: Grid) -> None:
    gx, gy, _ = grid.gravity(spec.orientation)
    norm = np.hypot(gx, gy)
    if norm < 1e-6:
        return
    # where the downhill direction points in plan view
    x0 = spec.domain.x[0] + 0.06 * (spec.domain.x[1] - spec.domain.x[0])
    y0 = spec.domain.y[1] - 0.10 * (spec.domain.y[1] - spec.domain.y[0])
    ax.annotate(
        "",
        xy=(x0 + 18 * gx / norm, y0 + 18 * gy / norm),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color="0.25", lw=1.4),
    )
    ax.text(
        x0 + 20 * gx / norm,
        y0 + 21 * gy / norm,
        "spád",
        fontsize=8,
        color="0.25",
        ha="center",
        va="bottom",
    )


def render(grid: Grid, spec: HandSpec, path: str | Path, dpi: int = 200) -> Path:
    """Write a shaded relief plan view of the hand to ``path``."""
    path = Path(path)
    z = np.where(grid.mask, grid.Z, np.nan)
    m = np.nanmax(z)

    cmap = plt.get_cmap("YlGnBu")
    base = cmap(Normalize(0.15, 1.0)(np.nan_to_num(z, nan=0.0) / m))
    base[~grid.mask] = (0.0, 0.0, 0.0, 0.0)

    # hillshade; azimuth measured from north, so -90 lights from the west
    ls = LightSource(azdeg=315, altdeg=40)
    shade = ls.hillshade(np.nan_to_num(z, nan=0.0), vert_exag=2.0,
                         dx=grid.resolution, dy=grid.resolution)
    rgb = base.copy()
    rgb[..., :3] *= (0.55 + 0.55 * shade)[..., None]

    fig, ax = plt.subplots(figsize=(9.0, 4.6), constrained_layout=True)
    ax.imshow(
        rgb,
        origin="lower",
        extent=(*spec.domain.x, *spec.domain.y),
        interpolation="nearest",
    )

    # contours every 2 mm, labelled sparsely
    levels = np.arange(0, m + 2, 2.0)
    cs = ax.contour(grid.X, grid.Y, np.where(grid.mask, grid.Z, np.nan),
                    levels=levels, colors="white", linewidths=0.35, alpha=0.55)
    ax.clabel(cs, levels=levels[2::2], fmt="%d", fontsize=4.5, inline_spacing=1)

    ax.contour(grid.X, grid.Y, np.where(grid.mask, grid.Z, np.nan),
               levels=[0.05], colors="0.2", linewidths=0.8)

    for f in spec.fingers:
        ax.plot([f.root[0], f.tip[0]], [f.root[1], f.tip[1]],
                color="0.3", lw=0.4, alpha=0.5, ls=":")
        ax.text(f.tip[0] + 2, f.tip[1], f.name, fontsize=6.5, color="0.25",
                va="center")

    _add_gravity_arrow(ax, spec, grid)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(0.15, 1.0))
    cb = fig.colorbar(sm, ax=ax, shrink=0.75, pad=0.01)
    cb.set_label("výška nad deskou (mm)")

    ax.set_aspect("equal")
    ax.set_xlabel("x (mm) — zápěstí → konečky")
    ax.set_ylabel("y (mm)")
    ax.set_title(
        f"{spec.name}: sklon {spec.orientation.tilt_deg:g}°, "
        f"roll {spec.orientation.roll_deg:g}°, "
        f"max {m:.1f} mm, plocha {grid.area_mm2:.0f} mm²"
    )
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
