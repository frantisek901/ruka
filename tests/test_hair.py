"""Tests for hair patterns and the anisotropy they create.

The point of the hair model is that it should make a direction *cheap* and the
perpendicular direction *expensive*.  These tests pin that down, and check that
every pattern respects the shape of the hand.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ruka.geometry import build, load
from ruka.hair import PATTERNS, generate
from ruka.hair.field import HairField

HANDS = Path(__file__).resolve().parents[1] / "hands"


@pytest.fixture(scope="module")
def grid():
    return build(load(HANDS / "abstract_v1.yaml"))


def test_every_pattern_generates_hairs_on_the_skin(grid):
    for name in PATTERNS:
        field = generate(grid, name, density=15, seed=3)
        assert len(field) > 100, f"{name} vyrobil příliš málo chlupů"
        assert grid.lookup_mask(field.x, field.y).all(), f"{name} dal chlup mimo kůži"


def test_density_is_honoured(grid):
    for density in (5, 20, 40):
        field = generate(grid, "poisson", density=density, seed=1)
        assert field.density_in(grid) == pytest.approx(density, rel=0.08)


def test_random_pattern_has_no_preferred_direction(grid):
    field = generate(grid, "poisson", density=20, seed=5)
    assert field.anisotropy() < 0.1


def test_aligned_pattern_has_a_strong_direction(grid):
    field = generate(grid, "aligned", density=20, angle_deg=30, seed=5)
    assert field.anisotropy() > 0.8
    assert field.mean_direction() == pytest.approx(np.radians(30), abs=0.1)


def test_distal_pattern_points_to_the_fingertips(grid):
    field = generate(grid, "distal", density=20, seed=5)
    assert abs(field.mean_direction()) < np.radians(5)


def test_vortex_is_tangential(grid):
    center = (40.0, 0.0)
    field = generate(grid, "vortex", center=center, density=20, seed=5)
    # for hairs well away from the centre, the direction is perpendicular to the
    # radius; check the median absolute cosine is small
    far = np.hypot(field.x - center[0], field.y - center[1]) > 10
    radial = np.arctan2(field.y[far] - center[1], field.x[far] - center[0])
    cos = np.abs(np.cos(field.angle[far] - radial))
    assert np.median(cos) < 0.15


def test_conductance_is_cheap_along_and_expensive_across(grid):
    field = generate(grid, "distal", density=25, seed=9)
    x = np.array([60.0])
    y = np.array([0.0])
    along = field.directional_conductance(x, y, np.array([1.0]), np.array([0.0]), 4.0)
    across = field.directional_conductance(x, y, np.array([0.0]), np.array([1.0]), 4.0)
    assert along[0] < 0.15 * across[0]


def test_conductance_is_isotropic_without_hairs(grid):
    empty = HairField(
        x=np.array([]), y=np.array([]), angle=np.array([]),
        length=np.array([]), diameter=np.array([]), stiffness=np.array([]),
    )
    cost = empty.directional_conductance(np.array([0.0]), np.array([0.0]),
                                         np.array([1.0]), np.array([0.0]), 4.0)
    assert cost[0] == 0.0


def test_tensor_agrees_with_direct_query(grid):
    field = generate(grid, "distal", density=25, seed=9)
    tensor = field.to_tensor(grid, radius=4.0)
    j, i = grid.to_index(60.0, 0.0)
    step_x = np.array([grid.resolution, 0.0])
    step_y = np.array([0.0, grid.resolution])
    direct = field.directional_conductance(
        np.full(2, grid.xs[int(i)]), np.full(2, grid.ys[int(j)]),
        step_x, step_y, 4.0, 1.0,
    )
    fast = tensor.cost(int(j), int(i), step_x, step_y, 1.0)
    # the tensor samples the window on the raster, the direct query on exact
    # coordinates, so the two cannot agree to the last digit -- only in ordering
    assert direct[0] < 0.1 * direct[1]
    assert fast[0] < 0.1 * fast[1]
    assert direct == pytest.approx(fast, abs=0.12)


def test_tensor_is_bounded(grid):
    for name in PATTERNS:
        field = generate(grid, name, density=25, seed=2)
        tensor = field.to_tensor(grid, 4.0)
        assert tensor.strength.min() >= 0.0
        assert tensor.strength.max() <= 1.0
        assert np.isfinite(tensor.cos2).all()
        assert np.isfinite(tensor.sin2).all()


def test_unknown_pattern_is_named_in_the_error(grid):
    with pytest.raises(ValueError, match="neznámý pattern"):
        generate(grid, "hřebínek")


def test_field_rejects_mismatched_arrays():
    with pytest.raises(ValueError, match="angle"):
        HairField(
            x=np.zeros(3), y=np.zeros(3), angle=np.zeros(2),
            length=np.ones(3), diameter=np.ones(3), stiffness=np.ones(3),
        )


def test_empty_field_has_no_direction():
    empty = HairField(
        x=np.array([]), y=np.array([]), angle=np.array([]),
        length=np.array([]), diameter=np.array([]), stiffness=np.array([]),
    )
    with pytest.raises(ValueError, match="prázdné"):
        empty.mean_direction()
    assert empty.anisotropy() == 0.0
