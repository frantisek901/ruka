"""Signed distance fields for the 2-D primitives that make up a hand outline.

Sign convention used throughout the package: **positive inside the shape,
negative outside**, in millimetres.  This is the opposite of the usual graphics
convention, but it makes the height-field code read naturally -- a point is
inside the hand when its distance is positive.

The formulas follow Inigo Quilez's analytical 2-D distance functions.  They are
approximate only where noted; exactness is checked against brute force in
``tests/test_sdf.py``.
"""

from __future__ import annotations

import numpy as np


def _np(values) -> np.ndarray:
    return np.asarray(values, dtype=float)


def sd_round_box(X, Y, center, half, radius) -> np.ndarray:
    """Rounded rectangle. Positive inside."""
    cx, cy = center
    hx, hy = half
    qx = np.abs(X - cx) - (hx - radius)
    qy = np.abs(Y - cy) - (hy - radius)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return -(outside + inside - radius)


def sd_capsule(X, Y, a, b, radius) -> np.ndarray:
    """Stadium: all points within ``radius`` of the segment ``a``-``b``."""
    return sd_round_cone(X, Y, a, b, radius, radius)


def sd_round_cone(X, Y, a, b, r1, r2) -> np.ndarray:
    """Tapered capsule ("round cone"): radius ``r1`` at ``a``, ``r2`` at ``b``.

    This is the primitive for fingers: a cylinder that narrows towards the tip,
    capped by a sphere at each end.  The three branches are the tip cap, the root
    cap, and the conical flank; the conditions select which of them the point
    projects onto.
    """
    ax, ay = a
    bx, by = b
    bax, bay = bx - ax, by - ay
    l2 = bax * bax + bay * bay
    if l2 <= 0.0:
        raise ValueError("round cone needs two distinct endpoints")
    il2 = 1.0 / l2

    rr = r1 - r2
    a2 = l2 - rr * rr

    pa_x, pa_y = X - ax, Y - ay
    y = pa_x * bax + pa_y * bay
    z = y - l2
    x2 = (pa_x * l2 - bax * y) ** 2 + (pa_y * l2 - bay * y) ** 2
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2

    cap_b = np.sqrt(x2 + z2) * il2 - r2
    cap_a = np.sqrt(x2 + y2) * il2 - r1
    flank = (np.sqrt(np.maximum(x2 * a2 * il2, 0.0)) + y * rr) * il2 - r1

    use_b = np.sign(z) * a2 * z2 > k
    use_a = np.sign(y) * a2 * y2 < k
    outside = np.select([use_b, use_a], [cap_b, cap_a], default=flank)
    return -outside


def sd_polygon(X, Y, vertices) -> np.ndarray:
    """Arbitrary simple polygon. Positive inside."""
    v = _np(vertices)
    if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3:
        raise ValueError("polygon needs at least three [x, y] vertices")
    n = len(v)
    dist2 = (X - v[0, 0]) ** 2 + (Y - v[0, 1]) ** 2
    sign = np.ones_like(dist2)

    j = n - 1
    for i in range(n):
        vix, viy = v[i]
        vjx, vjy = v[j]
        ex, ey = vjx - vix, vjy - viy
        wx, wy = X - vix, Y - viy
        t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0.0, 1.0)
        bx, by = wx - ex * t, wy - ey * t
        dist2 = np.minimum(dist2, bx * bx + by * by)

        # Winding test from Quilez: flip the sign for crossings on one side.
        below_i = Y >= viy
        below_j = Y < vjy
        right = ex * wy > ey * wx
        crossing = (below_i & below_j & right) | (~below_i & ~below_j & ~right)
        sign = np.where(crossing, -sign, sign)
        j = i
    return -sign * np.sqrt(dist2)
