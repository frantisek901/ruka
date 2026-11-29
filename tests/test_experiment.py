"""Tests for experiment design, running, storing and reading back."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ruka.experiment import (
    basin_grid,
    list_experiments,
    load_experiment,
    load_traces,
    replicate_starts,
    run_experiment,
    save_experiment,
)
from ruka.flow.l0 import FlowParams
from ruka.geometry import build, load
from ruka.hair import generate
from ruka.viz.basins import (
    REGION_ORDER,
    exit_region,
    finger_of,
    finger_regions,
    finger_spans,
    summarise_replicates,
)

HANDS = Path(__file__).resolve().parents[1] / "hands"
FLAT_DOWN = (0.0, 0.0, -1.0)


@pytest.fixture(scope="module")
def grid():
    return build(load(HANDS / "abstract_v1.yaml"))


@pytest.fixture(scope="module")
def spec():
    return load(HANDS / "abstract_v1.yaml")


def test_replicates_are_exact_without_jitter():
    starts = replicate_starts((10.0, 20.0), 5, jitter=0.0)
    assert starts.shape == (5, 2)
    assert np.allclose(starts, [10.0, 20.0])


def test_jitter_spreads_the_starts_but_not_far():
    starts = replicate_starts((10.0, 20.0), 200, jitter=0.5, seed=3)
    assert starts.std(axis=0) == pytest.approx(0.5, abs=0.08)
    assert np.abs(starts - [10.0, 20.0]).max() < 3.0


def test_jittered_starts_that_fall_off_the_hand_are_nudged_back(grid):
    # a point right at the silhouette is a hostile place to jitter
    starts = replicate_starts((172.0, 0.0), 100, jitter=2.0, seed=1, grid=grid)
    assert grid.lookup_mask(starts[:, 0], starts[:, 1]).all()


def test_basin_grid_lies_on_the_skin_and_away_from_the_edge(grid):
    starts = basin_grid(grid, spacing=10.0, margin=3.0)
    assert len(starts) > 20
    assert grid.lookup_mask(starts[:, 0], starts[:, 1]).all()

    eroded = grid.mask.copy()
    for _ in range(int(np.ceil(3.0 / grid.resolution))):
        eroded &= (
            np.roll(eroded, 1, 0) & np.roll(eroded, -1, 0)
            & np.roll(eroded, 1, 1) & np.roll(eroded, -1, 1)
        )
    js, iss = grid.to_index(starts[:, 0], starts[:, 1])
    assert eroded[js, iss].all(), "startovní bod příliš blízko okraji"


def test_basin_grid_rejects_zero_spacing(grid):
    with pytest.raises(ValueError, match="spacing"):
        basin_grid(grid, spacing=0.0)


def test_run_produces_one_row_per_drop(grid):
    starts = np.array([[40.0, -5.0]] * 12)
    exp = run_experiment("t", grid, None, starts, FlowParams(beta=3.0),
                         FLAT_DOWN, seed=1)
    table = exp.table()
    assert len(table["start_x"]) == 12
    assert set(table) >= {"end_x", "length_mm", "tortuosity", "exit"}


def test_table_requires_a_run(grid):
    from ruka.experiment.run import L0Experiment

    exp = L0Experiment(
        name="nope", grid=grid, hairs=None,
        starts=np.array([[40.0, -5.0]]), params=FlowParams(),
        gravity_vector=FLAT_DOWN,
    )
    with pytest.raises(RuntimeError, match="neběžel"):
        exp.table()


def test_summary_counts_exits(grid):
    starts = np.array([[40.0, -5.0]] * 20)
    exp = run_experiment("t", grid, None, starts, FlowParams(beta=3.0),
                         FLAT_DOWN, seed=2)
    summary = exp.summary()
    assert summary["n"] == 20
    assert sum(summary["exit_counts"].values()) == 20
    assert summary["length_median_mm"] > 0


def test_roundtrip_through_disk(grid, tmp_path):
    hairs = generate(grid, "distal", density=10, seed=3)
    starts = np.array([[40.0, -5.0], [50.0, 0.0], [60.0, 5.0]])
    exp = run_experiment("roundtrip", grid, hairs, starts, FlowParams(beta=3.0),
                         FLAT_DOWN, seed=7, notes="testovací běh")
    out = save_experiment(exp, tmp_path)

    assert (out / "drops.csv").is_file()
    assert (out / "meta.json").is_file()
    assert (out / "paths.npz").is_file()

    meta = load_experiment(out)
    assert meta["name"] == "roundtrip"
    assert meta["n_drops"] == 3
    assert meta["notes"] == "testovací běh"
    assert len(meta["drops"]) == 3
    assert meta["hairs"]["count"] == len(hairs)
    assert len(meta["hairs"]["sha256"]) == 64

    traces = load_traces(out)
    assert len(traces) == 3
    for original, again in zip(exp.traces, traces):
        assert np.array_equal(original.points, again.points)
        assert original.reason == again.reason


def test_meta_records_the_parameters_that_matter(grid, tmp_path):
    params = FlowParams(beta=4.5, stick_threshold=0.2, hair_barrier=2.0)
    exp = run_experiment("p", grid, None, np.array([[40.0, -5.0]]), params,
                         FLAT_DOWN, seed=1)
    out = save_experiment(exp, tmp_path)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["params"]["beta"] == 4.5
    assert meta["params"]["stick_threshold"] == 0.2
    assert meta["params"]["hair_barrier"] == 2.0
    assert meta["seed"] == 1
    assert len(meta["hand"]["z_sha256"]) == 64


def test_cannot_save_an_unrun_experiment(grid, tmp_path):
    from ruka.experiment.run import L0Experiment

    exp = L0Experiment(
        name="unrun", grid=grid, hairs=None,
        starts=np.array([[40.0, -5.0]]), params=FlowParams(),
        gravity_vector=FLAT_DOWN,
    )
    with pytest.raises(RuntimeError, match="neběžel"):
        save_experiment(exp, tmp_path)


def test_list_experiments(grid, tmp_path):
    for name in ("a", "b"):
        exp = run_experiment(name, grid, None, np.array([[40.0, -5.0]]),
                             FlowParams(beta=3.0), FLAT_DOWN, seed=1)
        save_experiment(exp, tmp_path)
    rows = list_experiments(tmp_path)
    assert [r["name"] for r in rows] == ["a", "b"]


def test_list_experiments_on_a_missing_directory(tmp_path):
    assert list_experiments(tmp_path / "nic") == []


# ------------------------------------------------------------------ regions
def test_exit_region_categories(spec):
    fingers = finger_spans(spec)
    assert exit_region(-10.0, 0.0, fingers) == "zápěstí"
    assert exit_region(60.0, 70.0, fingers) == "okraj dlaně"
    assert exit_region(150.0, -9.0, fingers) == "koneček"
    assert exit_region(120.0, -17.0, fingers) == "meziprstí"
    assert exit_region(120.0, -27.0, fingers) == "bok prstu"


def test_region_order_covers_every_label(spec):
    for y in (-60.0, -30.0, -17.0, 0.0, 60.0):
        for x in (-10.0, 60.0, 120.0, 150.0):
            assert exit_region(x, y, finger_spans(spec)) in REGION_ORDER


# ------------------------------------------------------- crown bifurcation
def test_a_drop_on_the_crown_is_not_biased_by_the_grid(grid):
    """The highest point of a finger is an unstable equilibrium.

    This is the project's central phenomenon, so it gets a test: a drop placed
    exactly on the crown must go to both sides, not always to the same one.  If
    this ever fails, something has introduced a systematic bias -- an off-by-half
    cell, an asymmetric kernel, a sign error.
    """
    from ruka.flow import simulate_batch
    from ruka.flow.l0 import FlowParams

    spec = load(HANDS / "abstract_v1.yaml")
    gravity = grid.gravity(spec.orientation)
    col = int(np.argmin(np.abs(grid.xs - 120.0)))
    on_finger = [
        (grid.ys[j], grid.Z[j, col])
        for j in range(grid.shape[0]) if grid.mask[j, col]
    ]
    crown_y = max(on_finger, key=lambda p: p[1])[0]

    traces = simulate_batch(
        grid, None, np.array([[120.0, crown_y]] * 120),
        FlowParams(beta=3.0), gravity, seed=5,
    )
    down = sum(1 for t in traces if t.end[1] < crown_y - 1.0)
    up = sum(1 for t in traces if t.end[1] > crown_y + 1.0)
    assert down >= 20 and up >= 20, f"rozdělení {down}:{up} je příliš jednostranné"
    assert down + up >= 0.9 * len(traces), "kapky mají skončit na jedné ze stran"


def test_hair_pattern_shifts_the_crown_bifurcation(grid):
    """Changing the hair pattern must change which side a crown drop takes.

    The crown is symmetric, so any asymmetry in the outcome comes from the hairs.
    """
    from ruka.flow import simulate_batch
    from ruka.flow.l0 import FlowParams

    spec = load(HANDS / "abstract_v1.yaml")
    gravity = grid.gravity(spec.orientation)
    col = int(np.argmin(np.abs(grid.xs - 120.0)))
    on_finger = [
        (grid.ys[j], grid.Z[j, col])
        for j in range(grid.shape[0]) if grid.mask[j, col]
    ]
    crown_y = max(on_finger, key=lambda p: p[1])[0]
    starts = np.array([[120.0, crown_y]] * 150)

    fractions = []
    for name in ("distal", "poisson"):
        hairs = generate(grid, name, density=20, seed=7)
        traces = simulate_batch(grid, hairs, starts, FlowParams(beta=3.0),
                                gravity, seed=5)
        fraction = np.mean([t.end[1] < crown_y - 1.0 for t in traces])
        fractions.append(fraction)

    # the two patterns must land on visibly different sides
    assert abs(fractions[0] - fractions[1]) > 0.1, f"poměry {fractions} jsou stejné"


# ------------------------------------------------- per-finger classification
def test_finger_of_matches_the_nearest_finger(spec):
    fingers = finger_spans(spec)
    for finger in spec.fingers:
        assert finger_of(finger.root[1], fingers) == finger.name


def test_finger_of_returns_none_off_the_fingers(spec):
    fingers = finger_spans(spec)
    assert finger_of(-60.0, fingers) is None
    assert finger_of(70.0, fingers) is None


def test_finger_regions_distinguishes_two_fingers_that_the_coarse_label_merges(
    spec,
):
    """The bug this function exists for.

    Two endpoints on different fingers were both "bok prstu", so the map claimed
    certainty where there was none.
    """
    fingers = finger_spans(spec)
    index = next(f for f in spec.fingers if f.name == "index")
    little = next(f for f in spec.fingers if f.name == "little")
    ends = np.array([
        [index.root[0] + 10.0, index.root[1]],
        [little.root[0] + 10.0, little.root[1]],
    ])
    coarse = {exit_region(x, y, fingers) for x, y in ends}
    assert coarse == {"bok prstu"}, "hrubý klasifikátor je opravdu slije"

    fine = finger_regions(ends, spec, fingers)
    assert len(set(fine)) == 2
    assert fine[0].startswith("index")
    assert fine[1].startswith("little")


def test_finger_regions_falls_back_for_off_finger_endpoints(spec):
    fingers = finger_spans(spec)
    ends = np.array([[-20.0, 0.0], [60.0, 70.0]])
    labels = finger_regions(ends, spec, fingers)
    assert labels[0] == "zápěstí"
    assert labels[1] == "okraj dlaně"


def test_finger_regions_marks_a_reached_tip(spec):
    fingers = finger_spans(spec)
    middle = next(f for f in spec.fingers if f.name == "middle")
    ends = np.array([[middle.tip[0] + 1.0, middle.root[1]],
                     [middle.root[0] + 5.0, middle.root[1]]])
    labels = finger_regions(ends, spec, fingers)
    assert "koneček" in labels[0]
    assert "bok" in labels[1]


def test_finger_granularity_finds_more_uncertainty_than_the_coarse_one(spec):
    """Finer labels must never claim *more* certainty than coarse ones."""
    fingers = finger_spans(spec)
    rng = np.random.default_rng(0)
    middle = next(f for f in spec.fingers if f.name == "middle")
    index = next(f for f in spec.fingers if f.name == "index")
    # a start whose replicates end on two different fingers
    group = np.array([
        [middle.tip[0], middle.root[1] + rng.normal(0, 1)],
        [middle.tip[0], middle.root[1] + rng.normal(0, 1)],
        [index.tip[0], index.root[1] + rng.normal(0, 1)],
        [index.tip[0], index.root[1] + rng.normal(0, 1)],
    ])
    coarse = summarise_replicates([group], fingers, granularity="coarse")
    fine = summarise_replicates([group], fingers, spec=spec, granularity="finger")
    assert fine["purity"][0] <= coarse["purity"][0]
