"""Tests for L2: the deformable patch with a pressure potential.

L2 is the reference level, so its tests check that it conserves what it should
conserves, that it refuses what it cannot represent, and that it puts a large
drop further than a small one -- the one qualitative prediction all three levels
must share.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ruka.flow.l0 import ExitReason
from ruka.flow.l2 import (
    L2Params,
    _translate,
    initial_patch,
    pressure,
    retention_kpa,
    simulate_batch_l2,
    simulate_one_l2,
    substrate_potential,
)
from ruka.geometry import build, load
from ruka.geometry.grid import Grid
from ruka.geometry.spec import Domain

HANDS = Path(__file__).resolve().parents[1] / "hands"


@pytest.fixture(scope="module")
def grid():
    return build(load(HANDS / "realistic_v1.yaml"))


def _plane(size: int = 101, resolution: float = 0.5, slope: float = 0.0) -> Grid:
    xs = np.arange(size) * resolution
    X, Y = np.meshgrid(xs, xs)
    Z = slope * X
    return Grid(
        domain=Domain(x=(0.0, xs[-1]), y=(0.0, xs[-1]), resolution=resolution),
        X=X, Y=Y, Z=Z, mask=np.ones_like(X, dtype=bool),
    )


# ---------------------------------------------------------------- the patch
def test_initial_patch_volume_matches_the_spherical_cap():
    plane = _plane()
    theta = np.radians(75.0)
    radius = 4.0
    expected = np.pi / 3 * radius**3 * (2 + np.cos(theta)) * (1 - np.cos(theta)) ** 2

    film = initial_patch(plane, (25.0, 25.0), radius)
    volume = float(film.sum()) * plane.resolution**2 / 1000.0
    assert volume == pytest.approx(expected, rel=0.01)


def test_initial_patch_is_inside_the_mask(grid):
    film = initial_patch(grid, (150.0, -9.0), 4.0)
    assert (film[~grid.mask] == 0).all()
    assert film.max() > 1000.0


def test_patch_that_does_not_fit_raises(grid):
    with pytest.raises(ValueError, match="nevešla"):
        initial_patch(grid, (-29.0, -74.0), 40.0)


# ------------------------------------------------------------ translation
def test_translation_conserves_volume():
    plane = _plane()
    film = initial_patch(plane, (25.0, 25.0), 4.0)
    before = float(film.sum())
    for shift in ((0.05, 0.0), (0.25, 0.0), (0.0, 0.3), (0.2, 0.2)):
        moved, changed = _translate(film, plane, shift, 20.0)
        assert changed
        assert float(moved.sum()) == pytest.approx(before, rel=1e-6)


def test_translation_moves_the_centre_of_mass_the_right_way():
    plane = _plane()
    film = initial_patch(plane, (25.0, 25.0), 4.0)

    def centre(f):
        w = f.sum()
        return (float((f * plane.X).sum() / w), float((f * plane.Y).sum() / w))

    x0, y0 = centre(film)
    moved, _ = _translate(film, plane, (0.5, 0.25), 20.0)
    x1, y1 = centre(moved)
    assert x1 == pytest.approx(x0 + 0.5, abs=0.05)
    assert y1 == pytest.approx(y0 + 0.25, abs=0.05)


def test_zero_shift_changes_nothing():
    plane = _plane()
    film = initial_patch(plane, (25.0, 25.0), 3.0)
    moved, changed = _translate(film, plane, (0.0, 0.0), 20.0)
    assert not changed
    assert np.array_equal(moved, film)


# --------------------------------------------------------------- potentials
def test_substrate_potential_is_flat_without_tilt_or_slope():
    plane = _plane()
    pot = substrate_potential(np.zeros(plane.shape), plane, 0.0, 0.0)
    assert np.abs(pot).max() < 1e-12


def test_substrate_potential_falls_along_the_tilt():
    plane = _plane()
    pot = substrate_potential(np.zeros(plane.shape), plane, 0.259, 0.0)
    # potential must decrease with x, since +x is downhill
    assert pot[50, 90] < pot[50, 50] < pot[50, 10]


def test_pressure_prefers_thick_liquid_less():
    """Liquid head presses down, so a thicker column has *lower* base pressure."""
    plane = _plane()
    thick = np.zeros(plane.shape)
    thin = np.zeros(plane.shape)
    thick[40:60, 40:60] = 3000.0
    thin[40:60, 40:60] = 1000.0
    p_thick = pressure(thick, np.zeros(plane.shape), plane, 0.0, 0.0)
    p_thin = pressure(thin, np.zeros(plane.shape), plane, 0.0, 0.0)
    centre = (50, 50)
    assert p_thick[centre] < p_thin[centre]


def test_retention_depends_on_the_contact_patch_not_the_film_height():
    """The barrier is set by the patch, so film height must not change it.

    An earlier version divided by the film's peak height, which made the barrier
    depend on how the patch happened to be initialised.  That is not the physics;
    the contact line does not know how deep the liquid behind it is.
    """
    tall = np.full((11, 11), 4000.0)
    short = np.full((11, 11), 1000.0)
    assert retention_kpa(tall, 4.0, L2Params()) == pytest.approx(
        retention_kpa(short, 4.0, L2Params())
    )


def test_retention_falls_with_drop_size():
    assert retention_kpa(None, 6.0, L2Params()) < retention_kpa(None, 4.0, L2Params())


# ------------------------------------------------------------------ behaviour
def test_l2_refuses_hairs(grid):
    hairs = type("H", (), {"x": np.array([1.0]), "y": np.array([1.0])})()
    with pytest.raises(NotImplementedError, match="chlupy"):
        simulate_one_l2(grid, hairs, (150.0, -9.0))


def test_start_off_the_hand_reports_it(grid):
    trace = simulate_one_l2(grid, None, (-29.0, -74.0))
    assert trace.reason is ExitReason.NO_SKIN


def test_large_drop_goes_further_than_small_on_a_slope():
    """The one qualitative prediction every level must agree on."""
    plane = _plane()
    gravity = (0.259, 0.0, -0.966)
    small = simulate_one_l2(plane, None, (15.0, 50.0),
                            L2Params(max_steps=60), gravity, None,
                            drop_radius_mm=2.0)
    big = simulate_one_l2(plane, None, (15.0, 50.0),
                          L2Params(max_steps=60), gravity, None,
                          drop_radius_mm=6.0)
    assert big.length_mm > small.length_mm


def test_l2_moves_downhill_not_sideways():
    plane = _plane()
    trace = simulate_one_l2(plane, None, (15.0, 50.0), L2Params(max_steps=60),
                            (0.259, 0.0, -0.966), None, drop_radius_mm=6.0)
    assert trace.end[0] > 15.0
    assert abs(trace.end[1] - 50.0) < 5.0


def test_l2_is_deterministic(grid):
    a = simulate_one_l2(grid, None, (150.0, -9.0), L2Params(max_steps=8),
                        grid.gravity(load(HANDS / "realistic_v1.yaml").orientation))
    b = simulate_one_l2(grid, None, (150.0, -9.0), L2Params(max_steps=8),
                        grid.gravity(load(HANDS / "realistic_v1.yaml").orientation))
    assert np.array_equal(a.points, b.points)


def test_batch_accepts_a_seed_and_ignores_it(grid):
    spec = load(HANDS / "realistic_v1.yaml")
    gravity = grid.gravity(spec.orientation)
    starts = np.array([[150.0, -9.0], [140.0, 10.0]])
    a = simulate_batch_l2(grid, None, starts, L2Params(max_steps=5), gravity, seed=1,
                          drop_radius_mm=4.0)
    b = simulate_batch_l2(grid, None, starts, L2Params(max_steps=5), gravity, seed=2,
                          drop_radius_mm=4.0)
    assert len(a) == len(b) == 2
    for x, y in zip(a, b):
        assert np.array_equal(x.points, y.points)
