"""L0: a drop as a biased random walk over the height field.

This is the cheap, readable level of the model.  It answers "where does a drop
end up, and how much does the answer depend on where it started" without claiming
to resolve the physics of the contact line.  L1 (later) adds the force balance.

The walk
--------
A drop sitting at a point can step to one of eight neighbours.  The probability
of each step is

.. math::

    p_i \\propto \\exp\\!\\Bigl[-\\beta\\,\\bigl(\\Delta h_i + g_i + c_i\\bigr)\\Bigr]

where

* :math:`\\Delta h_i` is the rise in height (a drop prefers to go down),
* :math:`g_i` is the component of the tilted gravity vector along the step,
* :math:`c_i` is the hair cost -- crossing the local hair direction costs energy,
* :math:`\\beta` is inverse temperature.  It is the single knob that sets how
  deterministic the flow looks: large :math:`\\beta` gives a stream that follows
  the steepest descent, small :math:`\\beta` gives a spreading pool.

Stopping
--------
A drop stops when it reaches the silhouette (it has run off the hand), or when
the cumulative cost of a step falls below a stick threshold -- that is pinning,
and at L0 it stands in for contact-angle hysteresis.  A maximum number of steps
prevents a drop from wandering forever in a flat spot.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from ruka.geometry.grid import Grid
from ruka.hair.field import HairField, HairTensor

#: The eight neighbours, in units of one pixel.
NEIGHBOURS = np.array(
    [
        [1, 0], [-1, 0], [0, 1], [0, -1],
        [1, 1], [1, -1], [-1, 1], [-1, -1],
    ],
    dtype=float,
)


class ExitReason(str, Enum):
    """Why a trace ended."""

    EDGE = "edge"          # ran off the silhouette
    STUCK = "stuck"        # pinned by the stick threshold
    MAX_STEPS = "max_steps"
    NO_SKIN = "no_skin"    # started outside the hand


@dataclass(frozen=True)
class DropTrace:
    """Path of one drop."""

    points: np.ndarray        # (n, 2) x, y in mm
    z: np.ndarray             # (n,) height along the path
    reason: ExitReason
    steps: int

    @property
    def start(self) -> tuple[float, float]:
        return float(self.points[0, 0]), float(self.points[0, 1])

    @property
    def end(self) -> tuple[float, float]:
        return float(self.points[-1, 0]), float(self.points[-1, 1])

    @property
    def length_mm(self) -> float:
        if len(self.points) < 2:
            return 0.0
        d = np.diff(self.points, axis=0)
        return float(np.hypot(d[:, 0], d[:, 1]).sum())

    @property
    def drop_mm(self) -> float:
        """Vertical descent, in mm."""
        return float(self.z[0] - self.z.min())

    @property
    def tortuosity(self) -> float:
        """Path length divided by the straight-line distance start to end."""
        if len(self.points) < 2:
            return 1.0
        straight = float(np.hypot(*(self.points[-1] - self.points[0])))
        if straight < 1e-9:
            return float("inf")
        return self.length_mm / straight


@dataclass(frozen=True)
class FlowParams:
    """All the knobs of L0 in one place, so an experiment can record them."""

    beta: float = 6.0            # inverse temperature, 1/mm
    step_mm: float | None = None  # default: one pixel diagonal
    #: Pinning threshold, in millimetres of head: the minimum net descent a step
    #: must offer before the drop will take it.  This is the L0 stand-in for
    #: contact-angle hysteresis -- the contact line has to be pushed past a
    #: barrier before it de-pins.  Zero disables pinning.
    stick_threshold: float = 0.0
    hair_barrier: float = 1.5     # mm of head per unit crossing
    hair_radius: float = 4.0      # mm, how far a hair's influence reaches
    gravity_weight: float = 2.0   # weight of the tilt term relative to height
    max_steps: int = 4000


def _neighbour_choices(grid: Grid, j: int, i: int) -> tuple[np.ndarray, np.ndarray]:
    """Neighbour indices and the horizontal step length for each."""
    ny, nx = grid.shape
    js = j + NEIGHBOURS[:, 1].astype(int)
    iss = i + NEIGHBOURS[:, 0].astype(int)
    valid = (js >= 0) & (js < ny) & (iss >= 0) & (iss < nx)
    return js, iss, valid


def simulate_one(
    grid: Grid,
    hairs: HairField | HairTensor | None,
    start_xy: tuple[float, float],
    params: FlowParams = FlowParams(),
    gravity: tuple[float, float, float] = (0.0, 0.0, -1.0),
    rng: np.random.Generator | None = None,
) -> DropTrace:
    """Walk one drop downhill from ``start_xy``.

    ``hairs`` may be the field itself or a precomputed
    :class:`~ruka.hair.field.HairTensor`; the tensor is much faster inside a
    batch and gives the same answer up to the sampling window.
    """
    rng = rng if rng is not None else np.random.default_rng()
    x0, y0 = float(start_xy[0]), float(start_xy[1])
    j, i = grid.to_index(x0, y0)
    j, i = int(j), int(i)

    if not grid.mask[j, i]:
        p = np.array([[x0, y0]])
        return DropTrace(points=p, z=np.array([0.0]), reason=ExitReason.NO_SKIN,
                         steps=0)

    res = grid.resolution
    step_len = np.hypot(NEIGHBOURS[:, 0], NEIGHBOURS[:, 1]) * res
    gx, gy, gz = gravity

    pts = [(grid.xs[i], grid.ys[j])]
    zs = [float(grid.Z[j, i])]
    cumulative = 0.0

    for _ in range(params.max_steps):
        js, iss, valid = _neighbour_choices(grid, j, i)
        if not valid.any():
            reason = ExitReason.EDGE
            break

        # Neighbour indices that fall off the grid are clamped only so the array
        # lookup is legal; `valid` is what decides whether they count.
        js_c = np.clip(js, 0, grid.shape[0] - 1)
        iss_c = np.clip(iss, 0, grid.shape[1] - 1)
        dh = np.where(valid, grid.Z[js_c, iss_c] - grid.Z[j, i], 1e3)
        on_skin = np.where(valid, grid.mask[js_c, iss_c], False)

        # a step off the hand is an exit: give it a large negative cost so the
        # drop takes it when it is at the silhouette
        edge = valid & ~on_skin
        dh = np.where(edge, -1e3, dh)

        # Gravity: the horizontal part of g projected on the step.  Stepping
        # *with* gravity lowers the potential, so the term enters negatively:
        # a drop prefers to go where gravity takes it.
        step_x = NEIGHBOURS[:, 0] * res
        step_y = NEIGHBOURS[:, 1] * res
        grav = -params.gravity_weight * (gx * step_x + gy * step_y)

        # hair cost
        if isinstance(hairs, HairTensor):
            cost = hairs.cost(j, i, step_x, step_y, params.hair_barrier)
        elif hairs is not None and len(hairs):
            cost = hairs.directional_conductance(
                np.full(8, grid.xs[i]), np.full(8, grid.ys[j]),
                step_x, step_y, params.hair_radius, params.hair_barrier,
            )
        else:
            cost = np.zeros(8)

        # All three terms are in millimetres of head: a drop on a slope of angle
        # alpha sees g*sin(alpha) of pull, which over one step is g_x * step.
        energy = dh + grav + cost
        energy = np.where(valid, energy, np.inf)

        logits = -params.beta * energy
        logits -= logits[valid].max()
        w = np.where(valid, np.exp(logits), 0.0)
        total = w.sum()
        if not np.isfinite(total) or total <= 0:
            reason = ExitReason.STUCK
            break
        p = w / total

        # Pinning: the drop only moves if some step descends by at least the
        # threshold.  Energy is negative when descending, so the test is
        # ``best > -threshold``.  Off-the-hand steps are excluded: leaving the
        # hand is always available at the silhouette and must not be read as the
        # drop being unable to move.
        if params.stick_threshold > 0:
            interior = np.where(valid & ~edge, energy, np.inf)
            if np.isfinite(interior).any():
                best = float(interior.min())
                if best > -params.stick_threshold:
                    reason = ExitReason.STUCK
                    break

        k = int(rng.choice(8, p=p))
        if edge[k]:
            pts.append((grid.xs[int(iss_c[k])], grid.ys[int(js_c[k])]))
            zs.append(0.0)
            reason = ExitReason.EDGE
            break

        j, i = int(js_c[k]), int(iss_c[k])
        pts.append((grid.xs[i], grid.ys[j]))
        zs.append(float(grid.Z[j, i]))
        cumulative += max(0.0, float(energy[k]))
    else:
        reason = ExitReason.MAX_STEPS

    return DropTrace(
        points=np.array(pts, dtype=float),
        z=np.array(zs, dtype=float),
        reason=reason,
        steps=len(pts) - 1,
    )


def simulate_batch(
    grid: Grid,
    hairs: HairField | HairTensor | None,
    starts: np.ndarray,
    params: FlowParams = FlowParams(),
    gravity: tuple[float, float, float] = (0.0, 0.0, -1.0),
    seed: int | None = None,
) -> list[DropTrace]:
    """Walk many drops, one after another, with reproducible randomness.

    A raw :class:`HairField` is converted to a tensor once here rather than on
    every step -- that is the difference between a minute and a second.
    """
    if isinstance(hairs, HairField):
        hairs = hairs.to_tensor(grid, params.hair_radius)
    rng = np.random.default_rng(seed)
    return [
        simulate_one(grid, hairs, (float(sx), float(sy)), params, gravity, rng)
        for sx, sy in np.atleast_2d(starts)
    ]
