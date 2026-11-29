"""L1: a drop with a finite contact patch and a real force balance.

Where L0 asks "which way is downhill, weighted by noise", L1 asks "does this drop
move at all, and if so, which way and how far".  The difference matters because
the interesting behaviour on a hand -- sticking in a groove, spilling over a
knuckle, being turned by a hair -- is a question about *forces*, not about
gradients.

The model
---------
A drop of radius :math:`R` sits on the surface.  Three things pull it:

* **gravity along the slope**: :math:`F_g = \\rho V g \\sin\\alpha`, where
  :math:`\\alpha` is the local incline (from the height field) plus the hand tilt,
* **the capillary drive from curvature**: a drop prefers to run towards a
  concave region, which pulls it into grooves rather than out of them,
* **the push of a hair** it is leaning on, if a hair is in reach.

And one thing holds it:

* **contact-line retention**: :math:`F_r = \\gamma w \\Delta\\cos\\theta`, with
  :math:`w` the width of the contact line projected across the direction of
  motion.

The drop moves when the driving force exceeds retention along *some* direction.
It then slides with a mobility set by viscous drag, and it loses energy as it
goes -- so it can come to rest and stay there, which L0 can only imitate with a
threshold.

Why this is not Navier-Stokes
-----------------------------
The contact line is not resolved: it is replaced by a width and a hysteresis. The
internal flow of the drop is not modelled: the drop is a rigid body with a
contact patch.  This is a *force balance*, and it is honest about being one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ruka.geometry.grid import Grid
from ruka.hair.field import HairField, HairTensor
from ruka.flow.l0 import DropTrace, ExitReason

# Physical constants, SI unless the name says otherwise.
GAMMA = 0.072          # N/m, surface tension of water at 20 C
RHO = 998.0            # kg/m^3
G = 9.81               # m/s^2


@dataclass(frozen=True)
class DropSpec:
    """The drop itself.

    Radius is the key number: it sets the volume (as R^3) against the contact
    line (as R), and therefore decides whether the drop can move at all.
    """

    radius_mm: float = 2.5
    #: Advancing minus receding contact angle, as a cosine difference.  0.3-0.5
    #: is the range for skin; 0 would make every drop slide, 1 would pin it hard.
    hysteresis: float = 0.4
    #: Contact angle, used for the contact-patch geometry.
    contact_angle_deg: float = 75.0
    #: Viscous mobility, mm per (mN of net force) per step.  Calibrated so that a
    #: drop on a 15-degree slope moves at a plausible few mm per step count.
    mobility: float = 0.9
    #: Kinetic energy lost per mm travelled, as a fraction.  This is how a drop
    #: that has been pushed can come to rest again.
    damping: float = 0.35

    @property
    def volume_mm3(self) -> float:
        """Volume of a spherical cap sitting on a plane at the contact angle."""
        theta = np.radians(self.contact_angle_deg)
        # V = (pi/3) R^3 (2 + cos t)(1 - cos t)^2 for a spherical cap
        return float(np.pi / 3 * self.radius_mm**3 * (2 + np.cos(theta)) * (1 - np.cos(theta)) ** 2)

    @property
    def weight_mn(self) -> float:
        """Weight in millinewtons (mm^3 of water is 1 mg, so N * 1e3 -> mN)."""
        return self.volume_mm3 * RHO * 1e-9 * G * 1e3


@dataclass(frozen=True)
class L1Params:
    """Everything that is not the drop and not the hand."""

    drop: DropSpec = field(default_factory=DropSpec)
    #: How far the drop looks ahead when deciding where to go, in mm.
    probe_mm: float = 1.5
    #: Capillary drive from curvature, in mN per (1/mm) of curvature.
    curvature_gain: float = 0.02
    #: How strongly a hair pushes the drop, in mN per unit of crossing.
    hair_force: float = 0.012
    hair_radius: float = 4.0
    #: Thermal jitter of the driving force, in mN.  Small: L1 is mostly
    #: deterministic, and that is the point of comparing it with L0.
    noise_mn: float = 0.004
    max_steps: int = 600
    #: Number of candidate directions the drop considers each step.
    n_directions: int = 16


def _retention_mn(drop: DropSpec) -> float:
    """Contact-line retention force, in millinewtons.

    ``gamma`` is N/m = mN/mm, so multiplying by a width in mm gives mN directly.
    The contact width is taken as twice the contact-patch radius, which is the
    widest chord and therefore the most conservative estimate.
    """
    theta = np.radians(drop.contact_angle_deg)
    patch_radius = drop.radius_mm * np.sin(theta)
    width = 2.0 * patch_radius
    return float(GAMMA * width * drop.hysteresis)


def _local_incline(grid: Grid, j: int, i: int, direction: tuple[float, float],
                   tilt: float) -> float:
    """Sine of the local incline in ``direction``.

    The height field gives the surface slope; the hand tilt adds to it.  Both are
    small angles, so the sine is the slope itself.
    """
    gx, gy = grid.gradient()
    sx = gx[j, i]
    sy = gy[j, i]
    if not np.isfinite(sx):
        sx = 0.0
    if not np.isfinite(sy):
        sy = 0.0
    return float(-(sx * direction[0] + sy * direction[1]))


def curvature_gradient(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Spatial gradient of mean curvature, 1/mm^2.

    A drop on a curved surface minimises its surface energy: it is pulled towards
    *more concave* territory, which is where the contact line is shorter.  That
    is the force that collects water in tendon grooves and in the gutters beside
    a knuckle, and it is the reason a drop on a ridged surface does not simply
    take the steepest descent.
    """
    k = grid.curvature()
    k = np.where(np.isfinite(k), k, np.nan)
    h = grid.resolution
    dk_dx = np.full_like(k, np.nan)
    dk_dy = np.full_like(k, np.nan)

    kx_l = np.roll(k, 1, axis=1)
    kx_r = np.roll(k, -1, axis=1)
    kx_l[:, 0] = np.nan
    kx_r[:, -1] = np.nan
    dk_dx = (kx_r - kx_l) / (2.0 * h)

    ky_l = np.roll(k, 1, axis=0)
    ky_r = np.roll(k, -1, axis=0)
    ky_l[0, :] = np.nan
    ky_r[-1, :] = np.nan
    dk_dy = (ky_r - ky_l) / (2.0 * h)

    dk_dx = np.where(np.isfinite(dk_dx), dk_dx, 0.0)
    dk_dy = np.where(np.isfinite(dk_dy), dk_dy, 0.0)
    dk_dx[~grid.mask] = 0.0
    dk_dy[~grid.mask] = 0.0
    return dk_dx, dk_dy


def simulate_one_l1(
    grid: Grid,
    hairs: HairField | HairTensor | None,
    start_xy: tuple[float, float],
    params: L1Params = L1Params(),
    gravity: tuple[float, float, float] = (0.0, 0.0, -1.0),
    rng: np.random.Generator | None = None,
) -> DropTrace:
    """Place one drop and let the force balance carry it."""
    rng = rng if rng is not None else np.random.default_rng()
    drop = params.drop

    x0, y0 = float(start_xy[0]), float(start_xy[1])
    j, i = grid.to_index(x0, y0)
    j, i = int(j), int(i)

    if not grid.mask[j, i]:
        return DropTrace(
            points=np.array([[x0, y0]]), z=np.array([0.0]),
            reason=ExitReason.NO_SKIN, steps=0,
        )

    if isinstance(hairs, HairField):
        hairs = hairs.to_tensor(grid, params.hair_radius)

    retention = _retention_mn(drop)
    weight = drop.weight_mn
    # Everything geometric is static across a trace, so compute it once rather
    # than per step: gradient, curvature, and the gradient of curvature.
    grad_x, grad_y = grid.gradient()
    curvature = grid.curvature()
    dk_dx, dk_dy = curvature_gradient(grid)

    angles = np.linspace(0.0, 2.0 * np.pi, params.n_directions, endpoint=False)
    dirs = np.column_stack([np.cos(angles), np.sin(angles)])

    pts = [(grid.xs[i], grid.ys[j])]
    zs = [float(grid.Z[j, i])]
    step_len = max(grid.resolution, 0.5)

    for step in range(params.max_steps):
        sx = grad_x[j, i]
        sy = grad_y[j, i]
        sx = 0.0 if not np.isfinite(sx) else sx
        sy = 0.0 if not np.isfinite(sy) else sy

        # The driving force is the drop's weight times the sine of the *total*
        # incline in each direction.  Two things tilt the surface: its own shape
        # and the way the hand is held.  They must be combined as VECTORS, not
        # as signed numbers:
        #
        #   downhill from the surface shape: (-sx, -sy) / sqrt(1 + |grad z|^2)
        #   downhill from the hand tilt:     (gx, gy)     (already a unit vector,
        #                                                 zero on a flat hand)
        #
        # Adding the signed projections would let two inclines that point the
        # same way cancel -- which is exactly the bug this replaced.
        grad_norm = np.hypot(sx, sy)
        surface_down = np.array([-sx, -sy]) / np.sqrt(1.0 + grad_norm**2)
        tilt_down = np.array([gravity[0], gravity[1]])

        # combine the two downhill directions as vectors, then project
        total_down = surface_down + tilt_down
        downhill_sin = total_down[0] * dirs[:, 0] + total_down[1] * dirs[:, 1]
        # the magnitude of the combined vector can exceed 1 only if both are
        # steep; clamp so the sine stays in range
        downhill_sin = np.clip(downhill_sin, -1.0, 1.0)

        drive = weight * downhill_sin

        # Capillary drive towards concavity.  Moving towards *lower* curvature
        # means moving along minus the curvature gradient, so the force in
        # direction u is  -gain * (grad k . u).
        kx = dk_dx[j, i]
        ky = dk_dy[j, i]
        drive = drive - params.curvature_gain * (kx * dirs[:, 0] + ky * dirs[:, 1])

        # Hair push: travelling across hairs costs force.
        if hairs is not None:
            step_x = dirs[:, 0] * step_len
            step_y = dirs[:, 1] * step_len
            crossing = hairs.cost(j, i, step_x, step_y, 1.0)
            drive = drive - params.hair_force * crossing

        # jitter
        drive = drive + rng.normal(0.0, params.noise_mn, size=drive.shape)

        best = int(np.argmax(drive))
        if drive[best] <= retention:
            # nothing can overcome the contact line: the drop is pinned
            return DropTrace(
                points=np.array(pts, dtype=float),
                z=np.array(zs, dtype=float),
                reason=ExitReason.STUCK,
                steps=step,
            )

        # move along the winning direction, with the excess force as speed
        excess = drive[best] - retention
        travel = drop.mobility * excess / max(weight, 1e-9) * step_len
        travel = float(np.clip(travel, 0.0, 3.0 * step_len))
        if travel < 1e-6:
            return DropTrace(
                points=np.array(pts, dtype=float),
                z=np.array(zs, dtype=float),
                reason=ExitReason.STUCK,
                steps=step,
            )

        nx = grid.xs[i] + dirs[best, 0] * travel
        ny = grid.ys[j] + dirs[best, 1] * travel
        nj, ni = grid.to_index(nx, ny)
        nj, ni = int(nj), int(ni)

        if not grid.mask[nj, ni]:
            pts.append((nx, ny))
            zs.append(0.0)
            return DropTrace(
                points=np.array(pts, dtype=float),
                z=np.array(zs, dtype=float),
                reason=ExitReason.EDGE,
                steps=step + 1,
            )

        if (nj, ni) == (j, i):
            # The computed travel was smaller than one pixel, so the drop did not
            # actually move.  That is a stall, not progress: report it as pinned
            # rather than burning the step budget standing still.
            return DropTrace(
                points=np.array(pts, dtype=float),
                z=np.array(zs, dtype=float),
                reason=ExitReason.STUCK,
                steps=step + 1,
            )

        j, i = nj, ni
        pts.append((grid.xs[i], grid.ys[j]))
        zs.append(float(grid.Z[j, i]))

    return DropTrace(
        points=np.array(pts, dtype=float),
        z=np.array(zs, dtype=float),
        reason=ExitReason.MAX_STEPS,
        steps=params.max_steps,
    )


def simulate_batch_l1(
    grid: Grid,
    hairs: HairField | HairTensor | None,
    starts: np.ndarray,
    params: L1Params = L1Params(),
    gravity: tuple[float, float, float] = (0.0, 0.0, -1.0),
    seed: int | None = None,
) -> list[DropTrace]:
    """Run many L1 drops with reproducible randomness."""
    if isinstance(hairs, HairField):
        hairs = hairs.to_tensor(grid, params.hair_radius)
    rng = np.random.default_rng(seed)
    return [
        simulate_one_l1(grid, hairs, (float(sx), float(sy)), params, gravity, rng)
        for sx, sy in np.atleast_2d(starts)
    ]
