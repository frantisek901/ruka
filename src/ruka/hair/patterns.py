"""Generators for hair patterns.

A pattern is a rule that places hairs and gives them a direction.  The rules here
are deliberately simple and named after what they look like, so that a
conversation about the model can stay in plain language: "try a radial pattern
around the knuckles", "make the hairs on the fingers point to the tips".

All generators take a :class:`~ruka.geometry.grid.Grid` because they must respect
the mask: a hair may only sit where there is skin.
"""

from __future__ import annotations

import numpy as np

from ruka.geometry.grid import Grid
from ruka.hair.field import HairField

#: Default hair size, in millimetres.  Values from the literature for the back
#: of a human hand; they are parameters, not truths.
DEFAULT_LENGTH = 7.0
DEFAULT_DIAMETER = 0.08
DEFAULT_STIFFNESS = 1.0


def _rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def _skin_points(grid: Grid, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly random points inside the mask."""
    inside = np.column_stack(np.nonzero(grid.mask))
    if len(inside) == 0:
        raise ValueError("maska ruky je prázdná")
    pick = rng.integers(0, len(inside), size=count)
    js, iss = inside[pick, 0], inside[pick, 1]
    # jitter within the cell so hairs do not snap to the raster
    jitter = rng.uniform(-0.5, 0.5, size=(count, 2)) * grid.resolution
    x = grid.X[js, iss] + jitter[:, 0]
    y = grid.Y[js, iss] + jitter[:, 1]
    return x, y


def _count_for(grid: Grid, density: float) -> int:
    area_cm2 = grid.area_mm2 / 100.0
    return int(round(density * area_cm2))


def _make_field(x, y, angle, **kw) -> HairField:
    n = len(x)
    return HairField(
        x=np.asarray(x, dtype=float),
        y=np.asarray(y, dtype=float),
        angle=np.asarray(angle, dtype=float),
        length=np.full(n, kw.get("length", DEFAULT_LENGTH)),
        diameter=np.full(n, kw.get("diameter", DEFAULT_DIAMETER)),
        stiffness=np.full(n, kw.get("stiffness", DEFAULT_STIFFNESS)),
    )


def poisson(grid: Grid, density: float = 20.0, seed: int | None = None, **kw) -> HairField:
    """Hairs at random locations with random orientations.

    This is the null model: no pattern at all.  Every other generator has to be
    compared against it, otherwise an apparent effect of "pattern" may just be
    the effect of having hairs.
    """
    rng = _rng(seed)
    n = _count_for(grid, density)
    x, y = _skin_points(grid, n, rng)
    angle = rng.uniform(0.0, np.pi, size=n)
    return _make_field(x, y, angle, **kw)


def aligned(grid: Grid, density: float = 20.0, angle_deg: float = 0.0,
            spread_deg: float = 10.0, seed: int | None = None, **kw) -> HairField:
    """All hairs roughly parallel, with a small spread."""
    rng = _rng(seed)
    n = _count_for(grid, density)
    x, y = _skin_points(grid, n, rng)
    base = np.radians(angle_deg)
    angle = base + np.radians(rng.normal(0.0, spread_deg, size=n))
    return _make_field(x, y, angle, **kw)


def distal(grid: Grid, density: float = 20.0, spread_deg: float = 15.0,
           seed: int | None = None, **kw) -> HairField:
    """Hairs pointing from the wrist towards the fingertips (+x).

    Anatomically this is close to the back of a hand, where the hair lies along
    the direction of the metacarpals.
    """
    return aligned(grid, density=density, angle_deg=0.0,
                   spread_deg=spread_deg, seed=seed, **kw)


def radial(grid: Grid, center: tuple[float, float] | None = None,
           density: float = 20.0, seed: int | None = None, **kw) -> HairField:
    """Hairs pointing away from a centre, like fur radiating from a whorl."""
    rng = _rng(seed)
    n = _count_for(grid, density)
    x, y = _skin_points(grid, n, rng)
    if center is None:
        center = (float(grid.xs.mean()), float(grid.ys.mean()))
    angle = np.arctan2(y - center[1], x - center[0])
    angle = angle + np.radians(rng.normal(0.0, 8.0, size=n))
    return _make_field(x, y, angle, **kw)


def vortex(grid: Grid, center: tuple[float, float] | None = None,
           density: float = 20.0, clockwise: bool = True,
           seed: int | None = None, **kw) -> HairField:
    """Hairs curling around a centre, tangential to the radius."""
    rng = _rng(seed)
    n = _count_for(grid, density)
    x, y = _skin_points(grid, n, rng)
    if center is None:
        center = (float(grid.xs.mean()), float(grid.ys.mean()))
    angle = np.arctan2(y - center[1], x - center[0]) + (0.5 * np.pi if clockwise else -0.5 * np.pi)
    angle = angle + np.radians(rng.normal(0.0, 8.0, size=n))
    return _make_field(x, y, angle, **kw)


def feather(grid: Grid, density: float = 20.0, seed: int | None = None, **kw) -> HairField:
    """Hairs fanning out from the wrist, crossing slightly: a herringbone.

    Two streams, one pointing down-left to up-right and one mirrored, so the
    local director alternates.  This is the pattern most likely to produce
    branching paths, and therefore the most interesting one to try first.
    """
    rng = _rng(seed)
    n = _count_for(grid, density)
    x, y = _skin_points(grid, n, rng)
    side = rng.integers(0, 2, size=n) * 2 - 1        # -1 or +1
    base = np.radians(18.0) * side
    angle = base + np.radians(rng.normal(0.0, 6.0, size=n))
    return _make_field(x, y, angle, **kw)


PATTERNS = {
    "poisson": poisson,
    "aligned": aligned,
    "distal": distal,
    "radial": radial,
    "vortex": vortex,
    "feather": feather,
}


def generate(grid: Grid, name: str = "poisson", **kwargs) -> HairField:
    """Dispatch to a named pattern."""
    if name not in PATTERNS:
        raise ValueError(
            f"neznámý pattern chlupů '{name}'; na výběr je {sorted(PATTERNS)}"
        )
    return PATTERNS[name](grid, **kwargs)
