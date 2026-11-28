"""Quick 3-D wireframe, to check the model is a solid and not a flat stain."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ruka.geometry.grid import Grid
from ruka.geometry.spec import HandSpec


def render(grid: Grid, spec: HandSpec, path: str | Path, stride: int = 3,
           dpi: int = 170) -> Path:
    path = Path(path)
    X = grid.X[::stride, ::stride]
    Y = grid.Y[::stride, ::stride]
    Z = np.where(grid.mask, grid.Z, np.nan)[::stride, ::stride]

    fig = plt.figure(figsize=(8.0, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_wireframe(X, Y, np.nan_to_num(Z, nan=0.0), rstride=1, cstride=1,
                      linewidth=0.25, color="#2a5d8f", alpha=0.75)
    ax.set_box_aspect((260, 150, 70))
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("výška (mm)")
    ax.view_init(elev=38, azim=-62)
    ax.set_title(f"{spec.name}: povrch ruky")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
