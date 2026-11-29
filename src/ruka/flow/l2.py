"""L2: a drop as a deformable patch of liquid, moved by a pressure potential.

The idea
--------
L1 treats the drop as a rigid body with a contact patch.  L2 keeps the drop's
*shape*: it is a field of liquid thickness, and the liquid flows from high
pressure to low.  Pressure at the base of the liquid is a single scalar
potential,

.. math::

    \\Pi = \\rho g\\,\\bigl(\\underbrace{z_s\\cos\\alpha}_{\\text{shape}}
          - \\underbrace{x\\sin\\alpha}_{\\text{tilt}}\\bigr)
          - \\rho g\\,h
          - \\gamma\\,\\kappa

with three terms that behave very differently:

* **substrate potential** -- where the surface sits in the gravity field.  The
  shape of the hand and the way it is held both enter here, and they enter the
  *same way*, which is why a palm that rises towards the knuckles and a hand
  tipped the other way can cancel -- a real effect, not a numerical one.
* **hydrostatic** -- thick liquid pushes harder, so liquid spreads from thick to
  thin.  This is what gives the drop its self-levelling behaviour.
* **capillary** -- surface tension resists curvature, so liquid moves towards
  concavity of the free surface.

Liquid flows down :math:`\\nabla\\Pi`.  At equilibrium the drop's free surface is
flat in the gravity potential, which is exactly the physical statement that a
drop on a slope has a tilted but flat top.

Why not the classical thin-film lubrication equation
----------------------------------------------------
Tried and rejected.  A 3 mm drop is not a thin film: the lubrication
approximation predicts metres per second for a millimetre-scale film, orders of
magnitude outside its own range of validity.  A confident fast wrong answer is
worse than a slower honest one.

Units
-----
Lengths in millimetres, thickness in micrometres, pressure in kPa.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ruka.geometry.grid import Grid
from ruka.flow.l0 import DropTrace, ExitReason

GAMMA = 0.072                      # N/m == mN/mm
RHO_G = 998.0 * 9.81 * 1e-9 * 1e3  # rho g in kPa per mm of head


@dataclass(frozen=True)
class L2Params:
    """Controls for the patch model."""

    relax_iters: int = 14
    relax_rate: float = 0.4
    max_steps: int = 300
    #: Cap on how far the patch is allowed to move between recorded positions.
    step_mm: float = 0.5
    #: Thickness in micrometres still counted as liquid.
    detect_um: float = 20.0
    #: Stop when this fraction of the liquid has left the hand.
    min_volume_fraction: float = 0.6
    #: Contact-line hysteresis, as a cosine difference (0.3-0.5 on skin).
    #: Without it the drop relaxes into a stationary shape and never departs:
    #: the front of the patch can only advance if the potential gain across the
    #: contact line beats this barrier.
    hysteresis: float = 0.4
    #: Contact angle in degrees, used for the retention width.
    contact_angle_deg: float = 75.0


def initial_patch(
    grid: Grid,
    start_xy: tuple[float, float],
    radius_mm: float,
    contact_angle_deg: float = 75.0,
) -> np.ndarray:
    """A parabolic cap of liquid, in micrometres, carrying the drop's volume.

    Volume is what L1 and L2 must share for a comparison to mean anything, so the
    patch is normalised to the spherical-cap volume of the same radius and
    contact angle.
    """
    theta = np.radians(contact_angle_deg)
    cap_volume = (
        np.pi / 3 * radius_mm**3 * (2 + np.cos(theta)) * (1 - np.cos(theta)) ** 2
    )
    patch_radius = radius_mm * np.sin(theta)

    r = np.hypot(grid.X - start_xy[0], grid.Y - start_xy[1])
    shape = np.where(
        grid.mask,
        np.clip(1.0 - (r / max(patch_radius, 1e-9)) ** 2, 0.0, 1.0),
        0.0,
    )
    area = float(shape.sum()) * grid.resolution**2
    if area <= 0:
        raise ValueError("kapka se nevešla na mřížku; zmenši ji nebo zjemni síť")
    return shape * (cap_volume / area) * 1000.0   # mm -> micrometres


_POTENTIAL_CACHE: dict = {}


def _substrate_potential_mm(
    substrate_mm: np.ndarray, grid: Grid, tilt_x: float, tilt_y: float
) -> np.ndarray:
    """``z_s - x sin(alpha) - y sin(beta)``, cached per (grid, tilt).

    The substrate does not change during a trace, and the tilt does not change at
    all, so this is recomputed once per grid and tilt rather than once per
    pressure evaluation.  Profiling put it at a third of the runtime.
    """
    key = (id(grid), round(tilt_x, 6), round(tilt_y, 6))
    cached = _POTENTIAL_CACHE.get(key)
    if cached is not None:
        return cached
    sub = np.nan_to_num(substrate_mm)
    out = sub - (tilt_x * grid.X + tilt_y * grid.Y)
    if len(_POTENTIAL_CACHE) > 8:      # keep the cache from growing without bound
        _POTENTIAL_CACHE.clear()
    _POTENTIAL_CACHE[key] = out
    return out


def pressure(
    thickness_um: np.ndarray,
    substrate_mm: np.ndarray,
    grid: Grid,
    tilt_x: float,
    tilt_y: float,
) -> np.ndarray:
    """Base pressure of the liquid, in kPa.  A scalar potential.

    Parameters
    ----------
    thickness_um
        Liquid thickness in micrometres.
    substrate_mm
        Height of the hand surface in millimetres, relative to the table.
    tilt_x, tilt_y
        The downhill direction in hand coordinates: a unit vector, zero on a
        flat hand.
    """
    h_mm = thickness_um / 1000.0
    dx = grid.resolution

    # Potential height of the substrate: its own shape minus how far the tilt has
    # lowered it.  A point lower in the gravity field is at lower potential, so
    # liquid runs towards it.
    potential = _substrate_potential_mm(substrate_mm, grid, tilt_x, tilt_y)

    # hydrostatic: liquid head presses down
    total = RHO_G * potential - RHO_G * h_mm

    # capillary: surface tension pulls towards concavity of the free surface
    padded = np.pad(h_mm, 1, mode="edge")
    curvature = (
        padded[:-2, 1:-1] + padded[2:, 1:-1]
        + padded[1:-1, :-2] + padded[1:-1, 2:]
        - 4.0 * h_mm
    ) / (dx * dx)
    total = total - GAMMA * curvature

    return np.where(grid.mask, total, np.nan)


def retention_kpa(thickness_um: np.ndarray, radius_mm: float,
                  params: L2Params) -> float:
    """Contact-line barrier, expressed as a pressure, in kPa.

    The same physics as L1's retention force, expressed per unit area of contact
    so it can be subtracted from the pressure potential.  With gamma in mN/mm,
    hysteresis as a cosine difference, and ``h_star`` the drop height in mm, the
    result is in kPa.

    where :math:`h_*` is the drop's height.  A taller, blunter drop feels a
    smaller barrier per unit area, which is why large drops move and small ones
    do not.
    """
    peak = float(np.max(thickness_um)) / 1000.0   # mm
    if peak <= 0:
        return 0.0
    return float(2.0 * GAMMA * params.hysteresis / peak)


def _active_window(thickness: np.ndarray, grid: Grid, margin: int = 4):
    """Bounding box of the liquid, with a margin, as row and column slices.

    Everything outside the box has zero thickness and cannot move, so relaxing it
    is pure waste.  On a 331 x 431 grid a drop covers a small fraction, and this
    is the single biggest saving available without changing the model.
    """
    liquid = thickness > 0
    if not liquid.any():
        return slice(0, 0), slice(0, 0)
    rows = np.nonzero(liquid.any(axis=1))[0]
    cols = np.nonzero(liquid.any(axis=0))[0]
    j0 = max(0, rows[0] - margin)
    j1 = min(thickness.shape[0], rows[-1] + margin + 1)
    i0 = max(0, cols[0] - margin)
    i1 = min(thickness.shape[1], cols[-1] + margin + 1)
    return slice(j0, j1), slice(i0, i1)


def _relax(
    thickness: np.ndarray,
    substrate: np.ndarray,
    grid: Grid,
    tilt_x: float,
    tilt_y: float,
    params: L2Params,
    volume0: float,
) -> np.ndarray:
    """Move liquid down the pressure gradient until the drop settles.

    Only the window containing the liquid is relaxed; the rest of the grid keeps
    its zero thickness.
    """
    h = grid.resolution
    for _ in range(params.relax_iters):
        js, iss = _active_window(thickness, grid)
        if thickness[js, iss].size == 0:
            return thickness

        # Work on a sub-grid; the pressure, its gradient and the divergence all
        # only involve the liquid and its immediate neighbourhood.
        sub_thickness = thickness[js, iss]
        sub_substrate = substrate[js, iss]
        sub_potential = _substrate_potential_mm(substrate, grid, tilt_x, tilt_y)[js, iss]
        sub_xy_x = grid.X[js, iss]
        sub_xy_y = grid.Y[js, iss]

        p = _pressure_on_patch(sub_thickness, sub_potential, h)
        if not np.isfinite(p).all():
            p = np.where(np.isfinite(p), p, float(np.nanmean(p)))

        gx = np.gradient(p, h, axis=1)
        gy = np.gradient(p, h, axis=0)

        # Mobility grows with the square of thickness: a thin film barely moves,
        # a deep patch moves freely.  This is what makes the model behave like a
        # drop rather than like a spreading puddle.
        h_mm = sub_thickness / 1000.0
        mobility = np.where(sub_thickness > params.detect_um, h_mm**2, 0.0)

        # Dimensional analysis, because picking this constant by eye is how the
        # first version ended up 1e-5 of the needed step and appeared to do
        # nothing.  The flux is in mm^2 (mobility, mm^2/kPa, times gradient,
        # kPa/mm).  Divergence of a flux over a cell of size h gives mm per
        # unit step, which is a thickness change in *millimetres*; thickness is
        # stored in micrometres, so the update needs a factor of 1000 * h.
        flux_x = -mobility * gx
        flux_y = -mobility * gy
        divergence = np.gradient(flux_x, h, axis=1) + np.gradient(flux_y, h, axis=0)

        # `relax_rate` is a dimensionless fraction of the maximum stable step
        sub_thickness = sub_thickness + divergence * h * 1000.0 * params.relax_rate
        sub_thickness = np.maximum(sub_thickness, 0.0)
        sub_thickness = np.minimum(sub_thickness, 5.0e4)

        thickness = thickness.copy()
        thickness[js, iss] = sub_thickness
        thickness = np.where(grid.mask, thickness, 0.0)

        total = float(thickness[grid.mask].sum())
        if total > 1e-9:
            thickness *= volume0 / total
    return thickness


def _pressure_on_patch(
    thickness_um: np.ndarray, substrate_potential_mm: np.ndarray, h: float
) -> np.ndarray:
    """Pressure on a small patch, all arrays the same shape.

    Split out of :func:`pressure` so the relaxation can work on a window without
    recomputing the whole grid.  Same physics, less arithmetic.
    """
    thickness_mm = thickness_um / 1000.0
    total = RHO_G * substrate_potential_mm - RHO_G * thickness_mm

    padded = np.pad(thickness_mm, 1, mode="edge")
    curvature = (
        padded[:-2, 1:-1] + padded[2:, 1:-1]
        + padded[1:-1, :-2] + padded[1:-1, 2:]
        - 4.0 * thickness_mm
    ) / (h * h)
    return total - GAMMA * curvature


def substrate_potential(
    substrate_mm: np.ndarray, grid: Grid, tilt_x: float, tilt_y: float
) -> np.ndarray:
    """Height of the surface in the gravity potential, in kPa.

    :math:`\\Pi_s = \\rho g\\,(z_s - x\\sin\\alpha - y\\sin\\beta)`.  This is the term
    that tells a drop which way the *hand* tilts, independent of whether the
    local surface is flat.
    """
    sub = np.nan_to_num(substrate_mm)
    return RHO_G * (sub - (tilt_x * grid.X + tilt_y * grid.Y))


def _contact_line_advance(
    thickness: np.ndarray,
    grid: Grid,
    tilt_x: float,
    tilt_y: float,
    substrate: np.ndarray,
    barrier: float,
    params: L2Params,
) -> tuple[float, float] | None:
    """Which way, and how far, the contact line can advance.

    The driving pressure difference is the drop's weight projected over its own
    contact length: :math:`\\rho g \\sin\\alpha \\cdot 2 R`.  If that does not
    beat the hysteresis barrier, the patch stays where it is and ``None`` is
    returned.  Otherwise it moves a fraction of a cell in the downhill direction.
    """
    liquid = thickness > params.detect_um
    if not liquid.any():
        return None

    # The advance is driven by the *long-wavelength* potential only: the
    # substrate shape plus the tilt.  The capillary and hydrostatic terms set the
    # drop's shape and have zero mean gradient over a symmetric drop, but on a
    # raster they carry discretisation noise of the same order as the driving
    # force -- which is how the first version ended up running sideways.
    p = substrate_potential(substrate, grid, tilt_x, tilt_y)
    p_filled = np.where(np.isfinite(p), p, 0.0)
    gx = np.gradient(p_filled, grid.resolution, axis=1)
    gy = np.gradient(p_filled, grid.resolution, axis=0)

    weight = thickness[liquid]
    gx_inside = float(np.average(gx[liquid], weights=weight))
    gy_inside = float(np.average(gy[liquid], weights=weight))

    # extent of the contact patch along the direction of travel
    contact_length = float(
        2.0 * np.sqrt(max(np.sum(liquid) * grid.resolution**2 / np.pi, 1e-9))
    )
    drive = np.hypot(gx_inside, gy_inside) * contact_length

    if drive <= barrier or drive <= 0:
        return None

    norm = np.hypot(gx_inside, gy_inside)
    ux = -gx_inside / norm
    uy = -gy_inside / norm
    # advance proportionally to how far the drive beats the barrier, capped so
    # the film cannot jump more than one cell per iteration
    gain = min(1.0, (drive - barrier) / max(drive, 1e-12))
    distance = gain * params.step_mm * 0.5
    return (ux * distance, uy * distance)


def _translate(
    thickness: np.ndarray, grid: Grid, shift: tuple[float, float], threshold: float
) -> tuple[np.ndarray, bool]:
    """Shift the whole film by a sub-cell amount, by bilinear resampling."""
    dx, dy = shift
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return thickness, False

    # sample the film at (x - dx, y - dy), i.e. move the pattern by (dx, dy)
    src_x = grid.X - dx
    src_y = grid.Y - dy
    si = (src_x - grid.domain.x[0]) / grid.resolution
    sj = (src_y - grid.domain.y[0]) / grid.resolution

    i0 = np.floor(si).astype(int)
    j0 = np.floor(sj).astype(int)
    fx = si - i0
    fy = sj - j0

    def sample(jj, ii):
        ok = (jj >= 0) & (jj < grid.shape[0]) & (ii >= 0) & (ii < grid.shape[1])
        return np.where(ok, thickness[np.clip(jj, 0, grid.shape[0] - 1),
                                     np.clip(ii, 0, grid.shape[1] - 1)], 0.0)

    out = (
        sample(j0, i0) * (1 - fx) * (1 - fy)
        + sample(j0, i0 + 1) * fx * (1 - fy)
        + sample(j0 + 1, i0) * (1 - fx) * fy
        + sample(j0 + 1, i0 + 1) * fx * fy
    )
    out = np.where(grid.mask, out, 0.0)
    return out, True


def simulate_one_l2(
    grid: Grid,
    hairs=None,
    start_xy: tuple[float, float] = (0.0, 0.0),
    params: L2Params = L2Params(),
    gravity: tuple[float, float, float] = (0.0, 0.0, -1.0),
    rng: np.random.Generator | None = None,
    *,
    drop_radius_mm: float = 4.0,
    contact_angle_deg: float = 75.0,
) -> DropTrace:
    """Evolve a patch and follow its centre of mass."""
    if hairs is not None and len(getattr(hairs, "x", np.array([]))):
        raise NotImplementedError(
            "L2 neumí chlupy. Model řeší výšku kapaliny, ne překážky; "
            "přidat chlupy by znamenalo jiný model, ne parametr."
        )

    j, i = grid.to_index(*start_xy)
    j, i = int(j), int(i)
    if not grid.mask[j, i]:
        return DropTrace(points=np.array([[start_xy[0], start_xy[1]]]),
                         z=np.array([0.0]), reason=ExitReason.NO_SKIN, steps=0)

    thickness = initial_patch(grid, start_xy, drop_radius_mm, contact_angle_deg)
    volume0 = float(thickness[grid.mask].sum())
    substrate = np.where(grid.mask, grid.Z, np.nan)

    tilt_x, tilt_y = gravity[0], gravity[1]

    # Position is tracked as continuous coordinates, not as a raster cell.  A
    # drop that advances a quarter of a millimetre per relaxation would round
    # straight back to where it started, and the trace would show a drop that
    # never moves while the film underneath it is visibly flowing.
    px, py = float(grid.xs[i]), float(grid.ys[j])
    pts = [(px, py)]
    zs = [float(grid.Z[j, i])]
    stalled = 0
    barrier = retention_kpa(thickness, drop_radius_mm, params)

    for step in range(params.max_steps):
        thickness = _relax(thickness, substrate, grid, tilt_x, tilt_y, params, volume0)

        shift = _contact_line_advance(
            thickness, grid, tilt_x, tilt_y, substrate, barrier, params
        )
        if shift is None:
            stalled += 1
            if stalled > 3:
                return DropTrace(points=np.array(pts), z=np.array(zs),
                                 reason=ExitReason.STUCK, steps=step)
            continue
        stalled = 0

        dx, dy = shift
        # cap the per-step advance so the trace stays readable
        dist = float(np.hypot(dx, dy))
        if dist > params.step_mm:
            dx *= params.step_mm / dist
            dy *= params.step_mm / dist

        nx, ny = px + dx, py + dy
        nj, ni = grid.to_index(nx, ny)
        nj, ni = int(nj), int(ni)

        thickness, _ = _translate(thickness, grid, (dx, dy), params.detect_um)
        total = float(thickness[grid.mask].sum())
        if total > 1e-9:
            thickness *= volume0 / total

        if not grid.mask[nj, ni]:
            px, py = nx, ny
            pts.append((px, py))
            zs.append(0.0)
            return DropTrace(points=np.array(pts), z=np.array(zs),
                             reason=ExitReason.EDGE, steps=step)

        px, py = nx, ny
        pts.append((px, py))
        zs.append(float(grid.Z[nj, ni]))
        j, i = nj, ni

    return DropTrace(points=np.array(pts), z=np.array(zs),
                     reason=ExitReason.MAX_STEPS, steps=params.max_steps)


def simulate_batch_l2(
    grid: Grid,
    hairs,
    starts: np.ndarray,
    params: L2Params = L2Params(),
    gravity: tuple[float, float, float] = (0.0, 0.0, -1.0),
    seed: int | None = None,
    **kwargs,
) -> list[DropTrace]:
    """L2 is deterministic, so ``seed`` is accepted and ignored."""
    return [
        simulate_one_l2(grid, hairs, (float(x), float(y)), params, gravity, None,
                        **kwargs)
        for x, y in np.atleast_2d(starts)
    ]
