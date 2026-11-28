"""Build a height field from a hand specification.

The hand is assembled from a handful of analytic solids -- a rounded box for the
wrist, a polygon for the palm, round cones for fingers, spheres for knuckles, and
round cones again for the webbing between fingers.  Each solid contributes a
local height profile; the profiles are combined with a smooth maximum, which is a
union of solids without the crease a hard ``max`` would leave.

Three anatomical facts drive the numbers:

* the highest point of a relaxed hand is the knuckle line, and the surface
  descends towards the wrist (``palm.wrist_fall``),
* the webbing between two fingers is a saddle well above the table, not a hole
  down to zero (``anatomy.webbing``),
* the side of a finger is nearly vertical where it meets the table, which is why
  a drop gets pinned there (``EDGE_ROLL_MM``).

Everything is in millimetres.
"""

from __future__ import annotations

import numpy as np

from ruka.geometry import sdf
from ruka.geometry.grid import Grid
from ruka.geometry.spec import Finger, HandSpec, Palm

#: Width of the rolled edge where the surface meets the table, in mm.  A hand
#: lying flat has a roughly quarter-circle fillet of this size; it is what makes
#: the silhouette slope vertical and therefore a pinning line for a drop.
EDGE_ROLL_MM = 4.0

#: Radius of the rounding applied where two solids meet, in mm.
UNION_BLEND_MM = 1.2


def _gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _masked_blur(z: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised convolution of ``z`` over ``mask`` only.

    Outside the hand the height is meaningless, so smoothing must not average
    it in.  Dividing by the smoothed mask is the standard normalised-convolution
    trick and it keeps the value at the silhouette at zero.
    """
    k = _gaussian_kernel(sigma)
    num = z * mask
    for axis in (0, 1):
        num = _convolve1d(num, k, axis)
        weight = _convolve1d(mask.astype(float), k, axis)
    weight = np.maximum(weight, 1e-12)
    out = num / weight
    return np.where(mask, out, 0.0)


def _convolve1d(a: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    pad = len(k) // 2
    pad_width = [(0, 0), (0, 0)]
    pad_width[axis] = (pad, pad)
    padded = np.pad(a, pad_width, mode="constant")
    out = np.zeros_like(a)
    for i, w in enumerate(k):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + a.shape[axis])
        out += w * padded[tuple(sl)]
    return out


def union(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Union of two solids: the higher of the two."""
    return np.maximum(a, b)


def edge_profile(d: np.ndarray, roll: float = EDGE_ROLL_MM) -> np.ndarray:
    """Cross-section of the rolled edge, from silhouette distance ``d``.

    Zero at ``d = 0``, one for ``d >= roll``.  Quarter circle, so the slope is
    vertical exactly at the silhouette.
    """
    u = np.clip(d / roll, 0.0, 1.0)
    return np.sqrt(np.maximum(0.0, 1.0 - (1.0 - u) ** 2))


def _envelope(d: np.ndarray) -> np.ndarray:
    return np.where(d > 0, edge_profile(d), 0.0)


def _outline_extent(outline) -> tuple[float, float, float, float]:
    xs = np.array([p[0] for p in outline])
    ys = np.array([p[1] for p in outline])
    return float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())


def palm_height(palm: Palm, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    d = sdf.sd_polygon(X, Y, palm.outline)
    env = _envelope(d)

    x_min, x_max, y_min, y_max = _outline_extent(palm.outline)
    if palm.dome.center is not None:
        cx, cy = palm.dome.center
    else:
        # the dome peaks in the distal third: that is where the knuckles are
        cx = x_min + 0.80 * (x_max - x_min)
        cy = 0.5 * (y_min + y_max)
    sx = max(1e-6, 0.5 * (x_max - x_min))
    sy = max(1e-6, 0.5 * (y_max - y_min))
    r2 = ((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2
    bump = np.maximum(0.0, 1.0 - r2) ** (0.5 * palm.dome.shape)

    # surface is highest distally and falls towards the wrist
    s = np.clip((X - x_min) / max(1e-9, x_max - x_min), 0.0, 1.0)
    z = env * (
        palm.height
        + palm.dome.amplitude * bump
        - palm.wrist_fall * (1.0 - s) ** 2
    )

    for g in palm.grooves:
        coord = Y if g.axis == "x" else X
        shape = np.exp(-(((coord - g.at) / g.width) ** 2))
        z = z + env * g.depth * shape
    return z


def finger_height(finger: Finger, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Upper surface of a finger lying on the table.

    The cross-section is a semi-ellipse: height falls to zero at the silhouette
    and peaks at ``height`` on the axis, with a vertical tangent where it meets
    the table.  That vertical tangent is the pinch line a drop gets pinned on, so
    it is the anatomically important part of the shape, not a cosmetic detail.

    Along the axis the half-width is interpolated from ``radius`` at the root to
    ``tip_radius`` at the tip; beyond the tip a spherical cap closes the finger.
    """
    ax, ay = finger.root
    bx, by = finger.tip
    abx, aby = bx - ax, by - ay
    l2 = max(abx * abx + aby * aby, 1e-12)

    px, py = X - ax, Y - ay
    s = (px * abx + py * aby) / l2
    s_c = np.clip(s, 0.0, 1.0)
    r = finger.radius + (finger.tip_radius - finger.radius) * s_c

    perp2 = np.maximum(px * px + py * py - ((px * abx + py * aby) ** 2) / l2, 0.0)
    perp = np.sqrt(perp2)

    def dome(distance: np.ndarray, radius: np.ndarray) -> np.ndarray:
        """Semi-elliptic profile: ``height`` on the axis, zero at ``radius``."""
        u = np.clip(distance / np.maximum(radius, 1e-9), 0.0, 1.0)
        return finger.height * np.sqrt(np.maximum(0.0, 1.0 - u * u))

    flank = np.where((s >= 0.0) & (s <= 1.0), dome(perp, r), 0.0)
    root_cap = np.where(s < 0.0, dome(np.hypot(px, py), np.full_like(s, finger.radius)), 0.0)
    tip_cap = np.where(
        s > 1.0,
        dome(np.hypot(X - bx, Y - by), np.full_like(s, finger.tip_radius)),
        0.0,
    )
    z = np.maximum(np.maximum(flank, root_cap), tip_cap)

    # longitudinal arch: the back of a finger is highest over the middle phalanx
    if finger.curve:
        z = z + finger.curve * np.sin(np.pi * s_c) * (z > 0)

    if finger.nail_from is not None:
        # The nail is a flat facet cut into the top of the distal phalanx: it
        # lowers the crown towards a plateau without opening a hole in it.
        t = np.clip((s - finger.nail_from) / max(1e-9, 1.0 - finger.nail_from), 0.0, 1.0)
        nail_env = t**0.5
        plateau = np.minimum(z, finger.height * 0.93)
        z = z * (1.0 - nail_env) + plateau * nail_env
    return np.maximum(z, 0.0)


def wrist_height(spec: HandSpec, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    w = spec.wrist
    d = sdf.sd_round_box(X, Y, w.center, w.half, w.radius)
    return _envelope(d) * (w.height + w.bump)


def knuckle_height(bump: float, radius: float, cx: float, cy: float,
                   X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    d = radius - np.hypot(X - cx, Y - cy)
    u = np.clip(d / max(1e-9, radius), 0.0, 1.0)
    return bump * np.sqrt(np.maximum(0.0, 1.0 - (1.0 - u) ** 2))


def webbing_height(web, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """A saddle filling the notch between two adjacent fingers."""
    d = sdf.sd_round_cone(X, Y, web.a, web.b, web.radius, web.radius)
    env = _envelope(d)
    ax, ay = web.a
    bx, by = web.b
    length2 = max((bx - ax) ** 2 + (by - ay) ** 2, 1e-9)
    s = np.clip(((X - ax) * (bx - ax) + (Y - ay) * (by - ay)) / length2, 0.0, 1.0)
    sag = getattr(web, "sag", 0.0)
    return env * (web.height - sag * np.sin(np.pi * s))


def silhouette(spec: HandSpec, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Signed distance to the outline: union of every footprint."""
    parts = [
        sdf.sd_round_box(X, Y, spec.wrist.center, spec.wrist.half, spec.wrist.radius),
        sdf.sd_polygon(X, Y, spec.palm.outline),
    ]
    for f in spec.fingers:
        parts.append(sdf.sd_round_cone(X, Y, f.root, f.tip, f.radius, f.tip_radius))
    for w in spec.webbing:
        parts.append(sdf.sd_round_cone(X, Y, w.a, w.b, w.radius, w.radius))
    dist = parts[0]
    for p in parts[1:]:
        dist = np.maximum(dist, p)
    return dist


def build(spec: HandSpec) -> Grid:
    """Rasterise a hand specification into a :class:`Grid`."""
    dom = spec.domain
    xs = np.linspace(dom.x[0], dom.x[1], dom.nx)
    ys = np.linspace(dom.y[0], dom.y[1], dom.ny)
    X, Y = np.meshgrid(xs, ys)

    mask = silhouette(spec, X, Y) > 0

    Z = np.zeros_like(X)
    Z = union(Z, wrist_height(spec, X, Y))
    Z = union(Z, palm_height(spec.palm, X, Y))
    for w in spec.webbing:
        Z = union(Z, webbing_height(w, X, Y))
    for f in spec.fingers:
        Z = union(Z, finger_height(f, X, Y))
    for k in spec.knuckles:
        Z = union(Z, knuckle_height(k.bump, k.radius, k.at[0], k.at[1], X, Y))

    # Round the creases left where two solids meet.  The smoothing is applied
    # inside the mask only, so the silhouette stays exactly on the table.
    Z = _masked_blur(Z, mask, sigma=UNION_BLEND_MM / dom.resolution)
    Z = np.where(mask, np.maximum(Z, 0.0), 0.0)
    return Grid(domain=dom, X=X, Y=Y, Z=Z, mask=mask)
