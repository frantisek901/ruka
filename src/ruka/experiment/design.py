"""Choosing where drops start.

Two designs, answering two different questions:

* :func:`replicate_starts` puts many drops at the *same* place.  The spread of
  their paths measures how much the outcome depends on noise.
* :func:`basin_grid` puts a grid of starts across the *whole* hand.  The pattern of
  where they end up is the catchment map -- how much the outcome depends on where
  you start.

Together they answer the question the project is really about: where on a hand is
the drop's fate decided, and where is it already decided by the shape?
"""

from __future__ import annotations

import numpy as np

from ruka.geometry.grid import Grid


def replicate_starts(
    start_xy: tuple[float, float],
    n: int,
    jitter: float = 0.0,
    seed: int | None = None,
    grid: Grid | None = None,
) -> np.ndarray:
    """``n`` copies of one starting point, optionally jittered.

    ``jitter`` is the standard deviation in millimetres.  Even "the same spot" is
    not exactly the same spot when a person places a drop, so a jitter of a few
    tenths of a millimetre is more honest than zero.
    """
    rng = np.random.default_rng(seed)
    base = np.tile(np.asarray(start_xy, dtype=float), (n, 1))
    if jitter > 0:
        base = base + rng.normal(0.0, jitter, size=base.shape)
    if grid is not None:
        base = _keep_on_skin(base, grid, start_xy)
    return base


def _keep_on_skin(points: np.ndarray, grid: Grid, fallback) -> np.ndarray:
    """Nudge points that fell off the hand back to the nearest skin pixel."""
    on_skin = grid.lookup_mask(points[:, 0], points[:, 1])
    if on_skin.all():
        return points
    if grid.lookup_mask(*fallback):
        points[~on_skin] = fallback
        return points
    js, iss = np.nonzero(grid.mask)
    skin = np.column_stack([grid.X[js, iss], grid.Y[js, iss]])
    for k in np.nonzero(~on_skin)[0]:
        d = np.hypot(skin[:, 0] - points[k, 0], skin[:, 1] - points[k, 1])
        points[k] = skin[int(np.argmin(d))]
    return points


def basin_grid(grid: Grid, spacing: float, margin: float = 3.0) -> np.ndarray:
    """A lattice of starts over the skin, at least ``margin`` mm from the edge.

    Starting exactly on the silhouette is meaningless -- the drop would leave
    immediately -- so the grid is restricted to interior pixels.
    """
    if spacing <= 0:
        raise ValueError("spacing musí být kladný")

    interior = grid.mask.copy()
    steps = max(1, int(np.ceil(margin / grid.resolution)))
    for _ in range(steps):
        interior &= (
            np.roll(interior, 1, 0) & np.roll(interior, -1, 0)
            & np.roll(interior, 1, 1) & np.roll(interior, -1, 1)
        )

    every = max(1, int(round(spacing / grid.resolution)))
    sampled = np.zeros_like(interior)
    sampled[::every, ::every] = interior[::every, ::every]

    js, iss = np.nonzero(sampled)
    return np.column_stack([grid.X[js, iss], grid.Y[js, iss]])
