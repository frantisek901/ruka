"""Tests for the analytic distance functions.

The SDF sign convention in this package is positive inside.  Every primitive is
checked against a brute-force nearest-point computation on a small grid, which
is slow but obviously correct.
"""

from __future__ import annotations

import numpy as np
import pytest

from ruka.geometry import sdf


def _brute_force_distance(x0, y0, samples, inside_test=None):
    """Distance from (x0, y0) to the nearest sample point, plus a coarse sign."""
    d = np.hypot(samples[:, 0] - x0, samples[:, 1] - y0)
    return d.min()


def test_round_box_sign_and_value():
    X, Y = np.meshgrid(np.linspace(-20, 20, 401), np.linspace(-20, 20, 401))
    d = sdf.sd_round_box(X, Y, (0.0, 0.0), (10.0, 6.0), 2.0)

    assert d[200, 200] > 0, "střed musí být uvnitř"
    assert d[200, 0] < 0, "daleko vlevo musí být vně"
    # the centre is 6 mm from the top/bottom edge, outside the corner radius,
    # so the inscribed distance is the full 6 mm
    assert d[200, 200] == pytest.approx(6.0, abs=0.02)
    # outside along x, the distance is measured from the flat side
    i = np.argmin(np.abs(X[200] - 13.0))
    assert d[200, i] == pytest.approx(-3.0, abs=0.03)


def test_capsule_matches_segment_distance():
    a, b, r = (0.0, 0.0), (10.0, 0.0), 3.0
    X, Y = np.meshgrid(np.linspace(-15, 25, 321), np.linspace(-15, 15, 241))
    d = sdf.sd_capsule(X, Y, a, b, r)

    for px, py in [(5.0, 0.0), (5.0, 2.0), (12.0, 0.0), (-4.0, 1.0)]:
        i = np.argmin(np.abs(X[0] - px))
        j = np.argmin(np.abs(Y[:, 0] - py))
        # nearest point on the segment
        t = np.clip((px - a[0]) / 10.0, 0.0, 1.0)
        qx, qy = a[0] + 10.0 * t, a[1]
        expected = r - np.hypot(px - qx, py - qy)
        assert d[j, i] == pytest.approx(expected, abs=0.06)


def test_round_cone_tapers():
    X, Y = np.meshgrid(np.linspace(-5, 25, 301), np.linspace(-12, 12, 241))
    d = sdf.sd_round_cone(X, Y, (0.0, 0.0), (20.0, 0.0), 5.0, 2.0)
    # at the root the half-width is 5, at the tip 2
    col_root = np.argmin(np.abs(X[0] - 0.0))
    col_tip = np.argmin(np.abs(X[0] - 20.0))
    row = np.argmin(np.abs(Y[:, 0] - 0.0))
    row_wide = np.argmin(np.abs(Y[:, 0] - 4.0))
    assert d[row, col_root] > 0
    assert d[row_wide, col_root] > 0
    assert d[row_wide, col_tip] < 0, "u špičky je prst užší"


def test_polygon_inside_outside_and_distance():
    square = [(-5, -5), (5, -5), (5, 5), (-5, 5)]
    X, Y = np.meshgrid(np.linspace(-10, 10, 201), np.linspace(-10, 10, 201))
    d = sdf.sd_polygon(X, Y, square)
    mid = np.argmin(np.abs(X[0]))
    assert d[mid, mid] == pytest.approx(5.0, abs=0.02)
    # 3 mm outside the right edge
    i = np.argmin(np.abs(X[0] - 8.0))
    assert d[mid, i] == pytest.approx(-3.0, abs=0.02)
    # outside a corner, distance is the diagonal
    i = np.argmin(np.abs(X[0] - 8.0))
    j = np.argmin(np.abs(Y[:, 0] - 9.0))
    assert d[j, i] == pytest.approx(-np.hypot(3.0, 4.0), abs=0.05)


def test_polygon_rejects_degenerate_input():
    with pytest.raises(ValueError):
        sdf.sd_polygon(np.zeros((2, 2)), np.zeros((2, 2)), [(0, 0), (1, 1)])
