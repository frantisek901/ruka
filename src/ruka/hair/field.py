"""A field of individual hairs on the surface of a hand.

Hairs are **not** part of the height field.  A hair is 0.1 mm across and the grid
is 0.5 mm, so rasterising hairs into ``Z`` would claim a resolution the model does
not have.  Instead each hair is an object with a base point, an orientation, a
length, a diameter and a stiffness, and it acts on a drop in two ways:

* **asymmetry** -- a drop slides more easily *along* a hair than *across* it,
* **barrier** -- a hair the drop has to cross costs energy, unless it can bend.

A :class:`HairField` is just arrays, so a thousand drops can query it without
looping over Python objects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HairField:
    """Arrays describing every hair on the hand.

    All lengths in millimetres, all angles in radians, measured from +x.
    """

    x: np.ndarray
    y: np.ndarray
    angle: np.ndarray
    length: np.ndarray
    diameter: np.ndarray
    stiffness: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.x)
        for name in ("y", "angle", "length", "diameter", "stiffness"):
            arr = getattr(self, name)
            if len(arr) != n:
                raise ValueError(f"hair field: '{name}' má {len(arr)} hodnot, x má {n}")

    def __len__(self) -> int:
        return len(self.x)

    def density_in(self, grid) -> float:
        """Hairs per square centimetre over the masked area of a grid."""
        area_cm2 = grid.area_mm2 / 100.0
        if area_cm2 <= 0:
            raise ValueError("maska nemá žádnou plochu")
        on_skin = grid.lookup_mask(self.x, self.y)
        return float(on_skin.sum()) / area_cm2

    def subset_in_polygon(self, polygon) -> "HairField":
        """Hairs whose base lies inside a polygon (used for region statistics)."""
        from ruka.geometry import sdf

        d = sdf.sd_polygon(self.x[None, :], self.y[None, :], polygon)[0]
        keep = d > 0
        return HairField(
            x=self.x[keep],
            y=self.y[keep],
            angle=self.angle[keep],
            length=self.length[keep],
            diameter=self.diameter[keep],
            stiffness=self.stiffness[keep],
        )

    def to_tensor(self, grid, radius: float = 4.0) -> "HairTensor":
        """Precompute the local hair orientation on the grid.

        The simulation asks for the local hair direction at every step of every
        drop, so recomputing a weighted average over all hairs each time is
        wasteful.  This collapses the field to two arrays -- a director and a
        strength -- which are then a plain array lookup.

        The director is stored as a doubled angle, which is the natural
        representation: a hair and the same hair reversed are the same object, so
        directions live on a half-turn, not a full turn.
        """
        return HairTensor.from_field(self, grid, radius)

    # ------------------------------------------------------------------ query
    def _strength_scale(self) -> float:
        """Weight of roughly three hairs, the scale at which anisotropy saturates."""
        w = self.length * self.stiffness
        if len(w) == 0:
            return 1.0
        return max(3.0 * float(np.median(w)), 1e-12)

    def directional_conductance(
        self,
        x: np.ndarray,
        y: np.ndarray,
        ux: np.ndarray,
        uy: np.ndarray,
        radius: float,
        hair_barrier: float = 1.0,
    ) -> np.ndarray:
        """Energy cost (mm of head) for moving along ``(ux, uy)`` at each point.

        The cost of a step is the barrier multiplied by how much the step runs
        *across* the local hairs rather than along them:

        .. math:: c = \\bar b \\,(1 - |\\cos\\varphi|)

        where :math:`\\varphi` is the angle between the step and the hair.  A step
        along a hair is free; a step across it costs the full barrier.  The local
        hair direction is a length-weighted vector average over the hairs within
        ``radius``, which is the discrete analogue of a director field.
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        ux = np.atleast_1d(np.asarray(ux, dtype=float))
        uy = np.atleast_1d(np.asarray(uy, dtype=float))

        if len(self.x) == 0:
            return np.zeros_like(x)

        # pairwise distances: (n_points, n_hairs)
        dx = x[:, None] - self.x[None, :]
        dy = y[:, None] - self.y[None, :]
        near = (dx * dx + dy * dy) <= radius * radius

        weight = np.where(near, self.length[None, :] * self.stiffness[None, :], 0.0)
        # director field, doubled-angle average so opposite directions agree
        cos2 = np.cos(2.0 * self.angle)[None, :]
        sin2 = np.sin(2.0 * self.angle)[None, :]
        wx = (weight * cos2).sum(axis=1)
        wy = (weight * sin2).sum(axis=1)
        norm = np.hypot(wx, wy)
        # no hairs nearby, or hairs cancelling out: isotropic
        has = norm > 1e-9
        dirx = np.where(has, wx / np.maximum(norm, 1e-9), 0.0)
        diry = np.where(has, wy / np.maximum(norm, 1e-9), 0.0)

        step_norm = np.maximum(np.hypot(ux, uy), 1e-12)
        sux = ux / step_norm
        suy = uy / step_norm
        # |cos| between the step and the local director; taking the absolute
        # value makes "along" and "anti-along" equally cheap, which is right:
        # a hair does not care which way the water flows over it.
        theta = 0.5 * np.arctan2(diry, dirx)
        along = np.abs(sux * np.cos(theta) + suy * np.sin(theta))

        # Strength of the anisotropy: saturates once a few hairs are in reach.
        # The same formula is used when the field is collapsed to a tensor, so
        # both code paths agree.
        mass = weight.sum(axis=1)
        strength = np.where(has, 1.0 - np.exp(-mass / self._strength_scale()), 0.0)
        return hair_barrier * strength * (1.0 - along)

    def to_director_field(self, grid, radius: float = 4.0):
        return self.to_tensor(grid, radius)

    def mean_direction(self, radius: float | None = None) -> float:
        """Length-weighted mean orientation, in radians."""
        if len(self.x) == 0:
            raise ValueError("prázdné pole chlupů nemá směr")
        w = self.length * self.stiffness
        return float(0.5 * np.arctan2((w * np.sin(2 * self.angle)).sum(),
                                      (w * np.cos(2 * self.angle)).sum()))

    def anisotropy(self) -> float:
        """Order parameter: 0 for randomly oriented hairs, 1 for fully aligned."""
        if len(self.x) == 0:
            return 0.0
        w = self.length * self.stiffness
        wx = (w * np.cos(2 * self.angle)).sum()
        wy = (w * np.sin(2 * self.angle)).sum()
        return float(np.hypot(wx, wy) / max(w.sum(), 1e-12))


@dataclass(frozen=True)
class HairTensor:
    """Local hair orientation and strength, sampled on a grid.

    ``cos2`` and ``sin2`` encode the doubled local angle, ``strength`` is between
    0 (no hairs nearby, or hairs cancelling) and 1 (dense aligned hairs).
    """

    cos2: np.ndarray
    sin2: np.ndarray
    strength: np.ndarray
    resolution: float

    @classmethod
    def from_field(cls, field: HairField, grid, radius: float) -> "HairTensor":
        ny, nx = grid.shape
        cos2 = np.zeros((ny, nx))
        sin2 = np.zeros((ny, nx))
        weight = np.zeros((ny, nx))

        if len(field) == 0:
            return cls(cos2, sin2, weight, grid.resolution)

        res = grid.resolution
        rad_cells = max(1, int(np.ceil(radius / res)))
        i0 = np.round((field.x - grid.domain.x[0]) / res).astype(int)
        j0 = np.round((field.y - grid.domain.y[0]) / res).astype(int)

        # accumulate with a separable triangular kernel, which approximates the
        # circular window closely enough and is a handful of numpy ops
        w = field.length * field.stiffness
        c2 = np.cos(2.0 * field.angle) * w
        s2 = np.sin(2.0 * field.angle) * w

        for dj in range(-rad_cells, rad_cells + 1):
            for di in range(-rad_cells, rad_cells + 1):
                if dj * dj + di * di > rad_cells * rad_cells:
                    continue
                js, iss = j0 + dj, i0 + di
                ok = (js >= 0) & (js < ny) & (iss >= 0) & (iss < nx)
                np.add.at(cos2, (js[ok], iss[ok]), c2[ok])
                np.add.at(sin2, (js[ok], iss[ok]), s2[ok])
                np.add.at(weight, (js[ok], iss[ok]), w[ok])

        norm = np.hypot(cos2, sin2)
        safe = np.maximum(norm, 1e-12)
        return cls(
            cos2=np.where(norm > 0, cos2 / safe, 1.0),
            sin2=np.where(norm > 0, sin2 / safe, 0.0),
            strength=1.0 - np.exp(-weight / field._strength_scale()),
            resolution=grid.resolution,
        )

    def cost(self, j, i, step_x, step_y, barrier: float) -> np.ndarray:
        """Hair cost for steps leaving pixel ``(j, i)``.

        The director and the step are both encoded as doubled angles, because a
        hair reversed is the same hair.  The magnitude of the cosine between them
        then follows from ``cos(2(theta - phi))``::

            |cos(theta - phi)| = sqrt((1 + cos(2(theta - phi))) / 2)
        """
        c2 = self.cos2[j, i]
        s2 = self.sin2[j, i]
        strength = self.strength[j, i]
        norm = np.maximum(np.hypot(step_x, step_y), 1e-12)
        ux = step_x / norm
        uy = step_y / norm
        # doubled angle of the step direction
        step_c2 = ux * ux - uy * uy
        step_s2 = 2.0 * ux * uy
        cos_2delta = c2 * step_c2 + s2 * step_s2
        cos_delta = np.sqrt(np.clip(0.5 * (1.0 + cos_2delta), 0.0, 1.0))
        return barrier * strength * (1.0 - cos_delta)
