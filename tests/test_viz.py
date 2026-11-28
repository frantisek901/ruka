"""Smoke tests for the figures.

Figures are hard to test meaningfully, so these check only what can be checked
without eyes: that a file is produced, that it is a valid PNG, and that the code
does not fall over on degenerate input (no drops, one drop).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ruka.flow.l0 import DropTrace, ExitReason
from ruka.geometry import build, load
from ruka.viz import basins, heatmap, paths, section, surface3d

HANDS = Path(__file__).resolve().parents[1] / "hands"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def hand():
    spec = load(HANDS / "abstract_v1.yaml")
    return spec, build(spec)


def _is_png(path: Path) -> bool:
    return path.is_file() and path.read_bytes()[:8] == PNG_MAGIC


def test_heatmap_and_section_and_3d(hand, tmp_path):
    spec, grid = hand
    assert _is_png(heatmap.render(grid, spec, tmp_path / "h.png", dpi=60))
    assert _is_png(section.render(grid, spec, tmp_path / "s.png", dpi=60))
    assert _is_png(surface3d.render(grid, spec, tmp_path / "3.png", dpi=60))


def test_section_at_an_explicit_x(hand, tmp_path):
    spec, grid = hand
    out = section.render(grid, spec, tmp_path / "s.png", at_x=110.0, dpi=60)
    assert _is_png(out)


def _fake_trace(points, reason=ExitReason.EDGE):
    pts = np.asarray(points, dtype=float)
    return DropTrace(points=pts, z=np.linspace(15, 0, len(pts)), reason=reason,
                     steps=len(pts) - 1)


def test_paths_figure_with_several_drops(hand, tmp_path):
    _, grid = hand
    traces = [
        _fake_trace([[40, -5], [80, -10], [120, -15], [160, -18]]),
        _fake_trace([[40, 5], [80, 8], [120, 10], [150, 9]], ExitReason.STUCK),
    ]
    out = paths.render_paths(grid, traces, tmp_path / "p.png", dpi=60)
    assert _is_png(out)


def test_paths_figure_with_a_single_point_trace(hand, tmp_path):
    _, grid = hand
    out = paths.render_paths(grid, [_fake_trace([[40, 0]], ExitReason.STUCK)],
                             tmp_path / "p.png", dpi=60)
    assert _is_png(out)


def test_basins_figure(hand, tmp_path):
    spec, grid = hand
    starts = np.array([[30.0, -5.0], [60.0, 0.0], [100.0, -9.0], [150.0, 20.0]])
    ends = np.array([[150.0, -9.0], [120.0, -17.0], [-20.0, 0.0], [60.0, 60.0]])
    out = basins.render_basins(
        grid, starts, ends, tmp_path / "b.png",
        fingers=basins.finger_spans(spec), dpi=60,
    )
    assert _is_png(out)


def test_basins_figure_with_spread_panel(hand, tmp_path):
    spec, grid = hand
    starts = np.array([[30.0, -5.0], [60.0, 0.0], [100.0, -9.0]])
    ends = np.array([[150.0, -9.0], [120.0, -17.0], [-20.0, 0.0]])
    out = basins.render_basins(
        grid, starts, ends, tmp_path / "b.png", spreads=np.array([1.0, 5.0, 2.0]),
        fingers=basins.finger_spans(spec), dpi=60,
    )
    assert _is_png(out)


def test_spread_map_figure(hand, tmp_path):
    _, grid = hand
    starts = np.array([[30.0, -5.0], [60.0, 0.0]])
    groups = [
        [_fake_trace([[30, -5], [60, 0]]), _fake_trace([[30, -5], [62, 3]])],
        [_fake_trace([[60, 0], [80, 0]]), _fake_trace([[60, 0], [80, 1]])],
    ]
    out = basins.render_spread_map(grid, starts, groups, tmp_path / "sp.png", dpi=60)
    assert _is_png(out)
