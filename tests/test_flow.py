"""Tests for the L0 random walk.

L0 is cheap, so it is tempting to trust it.  These tests check the three things
that would make it quietly wrong: that a drop goes downhill, that a flat surface
with no hairs gives an unbiased walk, and that the same seed gives the same paths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ruka.geometry import build, load
from ruka.hair import generate
from ruka.flow import ExitReason, simulate_batch, simulate_one
from ruka.flow.l0 import DropTrace, FlowParams

HANDS = Path(__file__).resolve().parents[1] / "hands"

FLAT_DOWN = (0.0, 0.0, -1.0)


@pytest.fixture(scope="module")
def grid():
    return build(load(HANDS / "abstract_v1.yaml"))


@pytest.fixture(scope="module")
def tilted(grid):
    spec = load(HANDS / "abstract_v1.yaml")
    return grid, grid.gravity(spec.orientation)


def test_drop_starting_off_the_hand_reports_it(grid):
    trace = simulate_one(grid, None, (-20.0, -65.0))
    assert trace.reason is ExitReason.NO_SKIN
    assert trace.steps == 0


def test_drop_reaches_the_edge(tilted):
    grid, grav = tilted
    trace = simulate_one(grid, None, (40.0, -5.0), FlowParams(beta=3.0), grav,
                         np.random.default_rng(1))
    assert trace.reason is ExitReason.EDGE
    assert trace.steps > 10
    # it must end outside or on the silhouette
    assert not grid.lookup_mask(*trace.end) or trace.end[0] > 100


def test_tilted_drop_moves_towards_the_fingertips(tilted):
    grid, grav = tilted
    traces = simulate_batch(grid, None, np.array([[20.0, 0.0]] * 40),
                            FlowParams(beta=3.0), grav, seed=4)
    ends = np.array([t.end for t in traces])
    assert ends[:, 0].mean() > 90.0, "spád ke konečkům se neprojevil"


def test_drop_falls_downhill_on_a_clean_slope(grid):
    """With gravity purely downhill in +x, almost every step must go +x."""
    traces = simulate_batch(grid, None, np.array([[30.0, 0.0]] * 20),
                            FlowParams(beta=4.0), (0.9, 0.0, -0.44), seed=8)
    for t in traces:
        d = np.diff(t.points, axis=0)
        if len(d) == 0:
            continue
        assert (d[:, 0] >= -0.01).mean() > 0.75


def test_no_drift_on_a_flat_surface_without_hairs(grid):
    """On flat ground with no tilt, left and right must be equally likely."""
    traces = simulate_batch(grid, None, np.array([[50.0, 0.0]] * 300),
                            FlowParams(beta=3.0, max_steps=200), FLAT_DOWN,
                            seed=21)
    dy = np.array([t.end[1] for t in traces])
    assert abs(np.median(dy)) < 6.0


def test_same_seed_gives_identical_paths(grid):
    a = simulate_batch(grid, None, np.array([[40.0, -5.0]] * 10),
                       FlowParams(beta=3.0), FLAT_DOWN, seed=5)
    b = simulate_batch(grid, None, np.array([[40.0, -5.0]] * 10),
                       FlowParams(beta=3.0), FLAT_DOWN, seed=5)
    for x, y in zip(a, b):
        assert np.array_equal(x.points, y.points)
        assert x.reason == y.reason


def test_different_seeds_diverge(grid):
    a = simulate_batch(grid, None, np.array([[40.0, -5.0]] * 30),
                       FlowParams(beta=3.0), FLAT_DOWN, seed=5)
    b = simulate_batch(grid, None, np.array([[40.0, -5.0]] * 30),
                       FlowParams(beta=3.0), FLAT_DOWN, seed=6)
    assert not np.array_equal(a[0].points, b[0].points)


def _bowl(mask_radius: float | None = None):
    """A shallow paraboloid bowl on a 20 x 20 mm patch.

    With ``mask_radius`` the patch is a disc, so there is a real silhouette to
    run off; without it the mask fills the grid and there is nowhere to go.
    """
    from ruka.geometry.grid import Grid
    from ruka.geometry.spec import Domain

    n = 41
    res = 0.5
    xs = np.arange(n) * res
    X, Y = np.meshgrid(xs, xs)
    Z = 5.0 + 0.02 * ((X - 10.0) ** 2 + (Y - 10.0) ** 2)
    if mask_radius is None:
        mask = np.ones_like(X, dtype=bool)
    else:
        mask = np.hypot(X - 10.0, Y - 10.0) < mask_radius
        Z = np.where(mask, Z, 0.0)
    return Grid(
        domain=Domain(x=(0.0, xs[-1]), y=(0.0, xs[-1]), resolution=res),
        X=X, Y=Y, Z=Z, mask=mask,
    )


def test_hysteresis_above_the_driving_force_pins_the_drop():
    """A threshold larger than any step can supply must stop the drop at once."""
    pit = _bowl()
    trace = simulate_one(pit, None, (10.0, 10.0),
                         FlowParams(beta=3.0, stick_threshold=50.0), FLAT_DOWN,
                         np.random.default_rng(1))
    assert trace.reason is ExitReason.STUCK
    assert trace.steps == 0


def test_a_small_threshold_lets_the_drop_slide_into_the_bottom():
    """A tiny threshold is satisfied on the slope, so the drop moves -- and then
    stops in the bottom, where there is genuinely no way down.  Both halves of
    that sentence are the model working."""
    pit = _bowl()
    trace = simulate_one(pit, None, (12.0, 10.0),
                         FlowParams(beta=3.0, stick_threshold=0.001), FLAT_DOWN,
                         np.random.default_rng(1))
    assert trace.steps > 0
    assert trace.reason is ExitReason.STUCK
    # it ended near the bottom, not still on the rim
    assert np.hypot(trace.end[0] - 10.0, trace.end[1] - 10.0) < 2.0


def test_a_drop_sitting_exactly_on_the_bottom_is_pinned_by_any_threshold():
    """At the exact minimum there is no descent available, so the drop stays."""
    pit = _bowl()
    trace = simulate_one(pit, None, (10.0, 10.0),
                         FlowParams(beta=3.0, stick_threshold=0.001), FLAT_DOWN,
                         np.random.default_rng(1))
    assert trace.reason is ExitReason.STUCK


def test_a_tilted_drop_runs_off_a_bowl_shaped_patch():
    """With tilt and no hysteresis, the drop leaves the disc."""
    pit = _bowl(mask_radius=8.0)
    trace = simulate_one(pit, None, (10.0, 10.0),
                         FlowParams(beta=3.0, max_steps=3000), (0.9, 0.0, -0.44),
                         np.random.default_rng(1))
    assert trace.reason is ExitReason.EDGE
    assert trace.end[0] > 13.0


def test_trace_metrics_are_consistent(tilted):
    grid, grav = tilted
    trace = simulate_one(grid, None, (40.0, -5.0), FlowParams(beta=3.0), grav,
                         np.random.default_rng(3))
    assert trace.length_mm >= 0.0
    assert trace.tortuosity >= 1.0 - 1e-9
    assert trace.drop_mm >= 0.0
    assert np.isclose(trace.points[0, 0], 40.0, atol=grid.resolution)


def test_hairs_change_the_outcome(tilted):
    """Aligned hairs across the slope must bend the path compared to no hairs."""
    grid, grav = tilted
    starts = np.array([[30.0, 0.0]] * 60)
    plain = simulate_batch(grid, None, starts, FlowParams(beta=3.0), grav, seed=31)
    across = generate(grid, "aligned", density=30, angle_deg=0.0, spread_deg=2.0, seed=7)
    # hairs pointing across the main flow: these are 90 deg to +x
    across.angle[:] = np.pi / 2
    hairy = simulate_batch(grid, across, starts, FlowParams(beta=3.0), grav, seed=31)
    y_plain = np.std([t.end[1] for t in plain])
    y_hairy = np.std([t.end[1] for t in hairy])
    assert y_hairy > y_plain


def test_trace_dataclass_handles_a_single_point():
    t = DropTrace(points=np.array([[0.0, 0.0]]), z=np.array([1.0]),
                  reason=ExitReason.STUCK, steps=0)
    assert t.length_mm == 0.0
    assert t.tortuosity == 1.0
    assert t.drop_mm == 0.0


def test_crown_bifurcation_is_robust_across_seeds(grid):
    """The split at the crown must not be an artefact of one random seed.

    If the spread between seeds were as large as the difference between hair
    patterns, the "pattern changes the outcome" claim would be meaningless.
    """
    spec = load(HANDS / "abstract_v1.yaml")
    gravity = grid.gravity(spec.orientation)
    col = int(np.argmin(np.abs(grid.xs - 120.0)))
    crown = max(
        ((grid.ys[j], grid.Z[j, col]) for j in range(grid.shape[0]) if grid.mask[j, col]),
        key=lambda p: p[1],
    )[0]

    starts = np.array([[120.0, crown]] * 120)
    plain, distal = [], []
    for seed in (1, 2, 3):
        for hairs, store in ((None, plain),
                             (generate(grid, "distal", density=20, seed=7), distal)):
            traces = simulate_batch(grid, hairs, starts, FlowParams(beta=3.0),
                                    gravity, seed=seed)
            down = sum(1 for t in traces if t.end[1] < crown - 1.0)
            up = sum(1 for t in traces if t.end[1] > crown + 1.0)
            store.append(down / max(down + up, 1))

    assert max(plain) - min(plain) < 0.15, "bez chlupů má být rozcestí symetrické"
    assert min(distal) > max(plain), "distal musí vychýlit víc, než kolik dělá šum"
