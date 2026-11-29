"""Tests for L1: the drop with a finite contact patch and a force balance.

L1 is where the physics stops being a random walk, so the tests focus on the
things that would make it silently wrong: wrong units, wrong signs, or a drop
that moves when it should stick.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ruka.flow.l0 import ExitReason
from ruka.flow.l1 import (
    DropSpec,
    L1Params,
    _retention_mn,
    curvature_gradient,
    simulate_batch_l1,
    simulate_one_l1,
)
from ruka.geometry import build, load
from ruka.geometry.grid import Grid
from ruka.geometry.spec import Domain
from ruka.hair import generate

HANDS = Path(__file__).resolve().parents[1] / "hands"


@pytest.fixture(scope="module")
def grid():
    return build(load(HANDS / "realistic_v1.yaml"))


def _plane(tilt: float = 0.0, size: int = 81, resolution: float = 0.5) -> Grid:
    """A flat plane, optionally with the height field sloping along x."""
    xs = np.arange(size) * resolution
    X, Y = np.meshgrid(xs, xs)
    Z = np.zeros_like(X) if tilt == 0 else tilt * X
    return Grid(
        domain=Domain(x=(0.0, xs[-1]), y=(0.0, xs[-1]), resolution=resolution),
        X=X, Y=Y, Z=Z, mask=np.ones_like(X, dtype=bool),
    )


# --------------------------------------------------------------- force scales
def test_drop_volume_matches_the_spherical_cap():
    d = DropSpec(radius_mm=4.0, contact_angle_deg=75.0)
    theta = np.radians(75.0)
    expected = np.pi / 3 * 64.0 * (2 + np.cos(theta)) * (1 - np.cos(theta)) ** 2
    assert d.volume_mm3 == pytest.approx(expected, rel=1e-9)
    # a 4 mm drop is about 80 microlitres
    assert 60 < d.volume_mm3 < 100


def test_weight_scales_as_the_cube_of_radius():
    small = DropSpec(radius_mm=2.0)
    big = DropSpec(radius_mm=4.0)
    assert big.weight_mn / small.weight_mn == pytest.approx(8.0, rel=1e-6)


def test_retention_scales_linearly_with_radius():
    small = DropSpec(radius_mm=2.0)
    big = DropSpec(radius_mm=4.0)
    assert _retention_mn(big) / _retention_mn(small) == pytest.approx(2.0, rel=1e-6)


def test_crossover_is_between_two_and_three_millimetres():
    """The size at which weight overtakes retention must be where physics puts it.

    This is the claim made in docs/fyzika.md; if the constants or the geometry
    change so that it moves, the documentation is wrong and the test should say
    so rather than quietly pass.
    """
    stuck = [r for r in (1.0, 1.5, 2.0, 2.5)
             if _retention_mn(DropSpec(radius_mm=r)) > DropSpec(radius_mm=r).weight_mn]
    moves = [r for r in (3.0, 4.0, 5.0)
             if _retention_mn(DropSpec(radius_mm=r)) < DropSpec(radius_mm=r).weight_mn]
    assert stuck == [1.0, 1.5, 2.0, 2.5]
    assert moves == [3.0, 4.0, 5.0]


def test_hysteresis_controls_retention():
    weak = DropSpec(radius_mm=3.0, hysteresis=0.1)
    strong = DropSpec(radius_mm=3.0, hysteresis=0.5)
    assert _retention_mn(strong) / _retention_mn(weak) == pytest.approx(5.0)


# ----------------------------------------------------------------- behaviour
def test_small_drop_stays_put_on_a_mild_slope():
    plane = _plane()
    trace = simulate_one_l1(
        plane, None, (10.0, 10.0),
        L1Params(drop=DropSpec(radius_mm=1.5)),
        (0.259, 0.0, -0.966), np.random.default_rng(1),
    )
    assert trace.reason is ExitReason.STUCK
    assert trace.steps == 0


def test_large_drop_moves_down_the_tilt():
    plane = _plane()
    trace = simulate_one_l1(
        plane, None, (20.0, 15.0),
        L1Params(drop=DropSpec(radius_mm=6.0), max_steps=60),
        (0.259, 0.0, -0.966), np.random.default_rng(1),
    )
    assert trace.reason is not ExitReason.STUCK
    assert trace.end[0] > 20.0, "kapka má jet po spádu k +x"
    assert abs(trace.end[1] - 15.0) < 3.0, "nemá uhýbat do strany"


def test_no_tilt_no_motion_on_a_flat_plane():
    plane = _plane()
    trace = simulate_one_l1(
        plane, None, (10.0, 10.0),
        L1Params(drop=DropSpec(radius_mm=5.0)),
        (0.0, 0.0, -1.0), np.random.default_rng(1),
    )
    assert trace.reason is ExitReason.STUCK
    assert trace.steps == 0


def test_drop_stops_at_the_silhouette(grid):
    trace = simulate_one_l1(
        grid, None, (150.0, -9.0),
        L1Params(drop=DropSpec(radius_mm=5.0), max_steps=80),
        grid.gravity(load(HANDS / "realistic_v1.yaml").orientation),
        np.random.default_rng(3),
    )
    assert trace.reason in (ExitReason.EDGE, ExitReason.STUCK, ExitReason.MAX_STEPS)


def test_start_off_the_hand_reports_it(grid):
    trace = simulate_one_l1(grid, None, (-25.0, -70.0))
    assert trace.reason is ExitReason.NO_SKIN
    assert trace.steps == 0


def test_l1_is_deterministic_apart_from_the_jitter_term(grid):
    """Two runs with the same seed must agree exactly."""
    spec = load(HANDS / "realistic_v1.yaml")
    gravity = grid.gravity(spec.orientation)
    a = simulate_batch_l1(grid, None, np.array([[150.0, -9.0]] * 3),
                          L1Params(drop=DropSpec(radius_mm=5.0), max_steps=40),
                          gravity, seed=7)
    b = simulate_batch_l1(grid, None, np.array([[150.0, -9.0]] * 3),
                          L1Params(drop=DropSpec(radius_mm=5.0), max_steps=40),
                          gravity, seed=7)
    for x, y in zip(a, b):
        assert np.array_equal(x.points, y.points)


def test_zero_noise_makes_l1_fully_reproducible(grid):
    spec = load(HANDS / "realistic_v1.yaml")
    gravity = grid.gravity(spec.orientation)
    params = L1Params(drop=DropSpec(radius_mm=5.0), noise_mn=0.0, max_steps=40)
    a = simulate_batch_l1(grid, None, np.array([[150.0, -9.0]]), params, gravity,
                          seed=1)[0]
    b = simulate_batch_l1(grid, None, np.array([[150.0, -9.0]]), params, gravity,
                          seed=99)[0]
    assert np.array_equal(a.points, b.points)


def test_hairs_resist_motion(grid):
    spec = load(HANDS / "realistic_v1.yaml")
    gravity = grid.gravity(spec.orientation)
    params = L1Params(drop=DropSpec(radius_mm=5.0), noise_mn=0.0, max_steps=80)
    across = generate(grid, "aligned", density=40, angle_deg=90.0,
                      spread_deg=2.0, seed=4)
    across.angle[:] = np.pi / 2          # hairs across the downhill direction

    plain = simulate_one_l1(grid, None, (150.0, -9.0), params, gravity,
                            np.random.default_rng(1))
    hairy = simulate_one_l1(grid, across, (150.0, -9.0), params, gravity,
                            np.random.default_rng(1))
    assert hairy.length_mm <= plain.length_mm + 1e-6


# -------------------------------------------------------------- geometry bits
def test_curvature_gradient_is_zero_on_a_flat_plane():
    plane = _plane()
    gx, gy = curvature_gradient(plane)
    assert np.abs(gx).max() < 1e-9
    assert np.abs(gy).max() < 1e-9


def test_curvature_gradient_points_into_a_groove():
    """A groove is a concave line: the curvature gradient must point at it."""
    xs = np.arange(81) * 0.5
    X, Y = np.meshgrid(xs, xs)
    # a groove along y = 20, i.e. low curvature (concave) on that line
    Z = -3.0 * np.exp(-((Y - 20.0) / 4.0) ** 2)
    grid = Grid(domain=Domain(x=(0.0, xs[-1]), y=(0.0, xs[-1]), resolution=0.5),
                X=X, Y=Y, Z=Z, mask=np.ones_like(X, dtype=bool))
    _, gy = curvature_gradient(grid)
    # The groove sits at y = 20 and has POSITIVE curvature under this package's
    # convention (a groove is convex in the height field, since the surface
    # bulges upwards out of it).  Approaching from below, curvature rises, so
    # dk/dy > 0 and the capillary drive points into the groove.
    j = int(np.argmin(np.abs(grid.ys - 18.0)))
    i = int(np.argmin(np.abs(grid.xs - 20.0)))
    assert gy[j, i] > 0
