"""Tests for the model comparison.

The comparison is the part of the project that produces claims like "L0 and L1
agree here and disagree there", so it has to be right about the trivial cases
before its output on real data means anything.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ruka.experiment.compare import (
    ModelRun,
    agreement_table,
    compare_models,
    summarise_comparison,
)
from ruka.flow.l0 import DropTrace, ExitReason, FlowParams
from ruka.flow.l1 import DropSpec, L1Params
from ruka.geometry import build, load
from ruka.viz.basins import finger_spans

HANDS = Path(__file__).resolve().parents[1] / "hands"


def _trace(points, reason=ExitReason.EDGE):
    pts = np.asarray(points, dtype=float)
    return DropTrace(points=pts, z=np.linspace(10, 0, len(pts)), reason=reason,
                     steps=len(pts) - 1)


def test_model_run_summarises_a_batch():
    run = ModelRun(name="X", traces=[
        _trace([[0, 0], [10, 0]]),
        _trace([[0, 5], [10, 5]], ExitReason.STUCK),
    ])
    assert run.exit_counts() == {"edge": 1, "stuck": 1}
    assert run.ends().shape == (2, 2)
    assert run.median_length() == pytest.approx(10.0)


def test_agreement_table_reports_identity_as_total_agreement():
    a = ModelRun("A", [_trace([[0, 0], [10, 0]]), _trace([[0, 1], [10, 1]])])
    b = ModelRun("B", [_trace([[0, 0], [10, 0]]), _trace([[0, 1], [10, 1]])])
    table = agreement_table({"A": a, "B": b})
    assert table["distance_A_B"].tolist() == [0.0, 0.0]
    assert table["same_region_A_B"].all()


def test_agreement_table_measures_distance_and_region():
    a = ModelRun("A", [_trace([[0, 0], [10, 0]])])
    b = ModelRun("B", [_trace([[0, 0], [10, 3]])])
    table = agreement_table({"A": a, "B": b})
    assert table["distance_A_B"][0] == pytest.approx(3.0)
    # both ends are in the same coarse region of the hand
    assert table["same_region_A_B"][0]


def test_agreement_table_handles_three_models():
    traces = [_trace([[0, 0], [10, 0]])]
    runs = {name: ModelRun(name, list(traces)) for name in ("L0", "L1", "L2")}
    table = agreement_table(runs)
    for pair in ("L0_L1", "L0_L2", "L1_L2"):
        assert f"distance_{pair}" in table
        assert f"same_region_{pair}" in table


def test_summary_contains_every_pair():
    traces = [_trace([[0, 0], [10, 0]])]
    runs = {name: ModelRun(name, list(traces)) for name in ("L0", "L1", "L2")}
    summary = summarise_comparison(runs)
    assert set(summary["models"]) == {"L0", "L1", "L2"}
    assert set(summary["pairs"]) == {"L0_vs_L1", "L0_vs_L2", "L1_vs_L2"}
    for info in summary["pairs"].values():
        assert info["same_region_fraction"] == pytest.approx(1.0)
        assert info["median_endpoint_distance_mm"] == pytest.approx(0.0)


@pytest.fixture(scope="module")
def hand():
    spec = load(HANDS / "realistic_v1.yaml")
    grid = build(spec)
    return spec, grid


def test_compare_models_runs_the_requested_subset(hand):
    spec, grid = hand
    gravity = grid.gravity(spec.orientation)
    starts = np.array([[150.0, -9.0], [140.0, 10.0]])
    runs = compare_models(
        grid, None, starts, FlowParams(beta=3.0),
        L1Params(drop=DropSpec(radius_mm=5.0), max_steps=20), gravity,
        seed=1, models=("L0", "L1"),
    )
    assert set(runs) == {"L0", "L1"}
    assert len(runs["L0"].traces) == 2
    assert len(runs["L1"].traces) == 2


def test_compare_models_can_add_l2(hand):
    spec, grid = hand
    gravity = grid.gravity(spec.orientation)
    runs = compare_models(
        grid, None, np.array([[150.0, -9.0]]), FlowParams(beta=3.0),
        L1Params(drop=DropSpec(radius_mm=5.0), max_steps=10), gravity,
        seed=1, models=("L0", "L2"), drop_radius_mm=5.0,
    )
    assert set(runs) == {"L0", "L2"}


def test_compare_models_uses_the_hand_fingers_for_regions(hand):
    spec, grid = hand
    gravity = grid.gravity(spec.orientation)
    runs = compare_models(
        grid, None, np.array([[150.0, -9.0]]), FlowParams(beta=3.0),
        L1Params(drop=DropSpec(radius_mm=5.0), max_steps=10), gravity,
        seed=1, models=("L0", "L1"),
    )
    table = agreement_table(runs, fingers=finger_spans(spec))
    assert "region_L0" in table
    assert "region_L1" in table
