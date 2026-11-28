"""Cross-section through the hand, across the long axis.

The point of this figure is to make the inter-finger valley and the rolled edge
visible as numbers, not just as colour: the valley depth is what a drop has to
cross, and the edge slope is where it gets pinned.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ruka.geometry.grid import Grid
from ruka.geometry.spec import HandSpec


def render(
    grid: Grid,
    spec: HandSpec,
    path: str | Path,
    at_x: float | None = None,
    dpi: int = 200,
) -> Path:
    """Write a section plot along y at ``at_x`` (default: mid-palm)."""
    path = Path(path)
    if at_x is None:
        xs = np.array([p[0] for p in spec.palm.outline])
        at_x = float(xs.mean()) + 0.35 * float(xs.max() - xs.min())

    x = spec.domain.x[0] + np.arange(grid.shape[1]) * grid.resolution
    i = int(np.argmin(np.abs(x - at_x)))
    y = spec.domain.y[0] + np.arange(grid.shape[0]) * grid.resolution

    z = grid.Z[:, i]
    m = grid.mask[:, i]
    gy = np.where(m, z, np.nan)

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.4, 6.2), sharex=True,
                                  constrained_layout=True,
                                  gridspec_kw={"height_ratios": [2.2, 1]})

    ax.fill_between(y, 0, gy, color="#7fb2d6", alpha=0.65, step="mid")
    ax.plot(y, gy, color="#1f4e79", lw=1.4)
    ax.axhline(0, color="0.3", lw=0.8)

    # annotate the two extremes of the profile
    if np.isfinite(gy).any():
        ymax_i = int(np.nanargmax(gy))
        ax.annotate(f"hřeben {gy[ymax_i]:.1f} mm",
                    xy=(y[ymax_i], gy[ymax_i]),
                    xytext=(0, 10), textcoords="offset points",
                    fontsize=8, ha="center")
        inside = np.where(np.isfinite(gy))[0]
        if len(inside):
            ymin_i = inside[int(np.nanargmin(gy[inside]))]
            ax.annotate(f"údolí {gy[ymin_i]:.1f} mm",
                        xy=(y[ymin_i], gy[ymin_i]),
                        xytext=(0, -14), textcoords="offset points",
                        fontsize=8, ha="center")

    ax.set_ylabel("výška (mm)")
    ax.set_title(f"řez v x = {x[i]:.1f} mm")

    slope = np.full_like(z, np.nan)
    if m.sum() >= 3:
        ys_idx = np.where(m)[0]
        lo, hi = ys_idx.min(), ys_idx.max()
        slope[lo:hi + 1] = np.gradient(z[lo:hi + 1], grid.resolution)
    ax2.plot(y, np.degrees(np.arctan(np.abs(slope))), color="#a83232", lw=1.2)
    ax2.set_ylabel("|sklon| (°)")
    ax2.set_xlabel("y (mm)")
    ax2.set_ylim(0, 90)
    ax2.axhline(90, color="0.7", lw=0.6, ls=":")

    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
