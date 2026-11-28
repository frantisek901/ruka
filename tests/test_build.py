"""Tests for the height field built from a hand specification.

These tests stop the model from silently becoming a flat stain or a spiky mess:
they pin down anatomy-level properties that must hold for any sane hand, not
exact pixel values.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from ruka.geometry import build, load

HANDS = Path(__file__).resolve().parents[1] / "hands"


@pytest.fixture(scope="module")
def hand():
    spec = load(HANDS / "abstract_v1.yaml")
    return spec, build(spec)


def _label(mask: np.ndarray) -> tuple[int, np.ndarray]:
    """Tiny flood-fill labelling, 4-connected. Returns (count, labels)."""
    labels = np.zeros(mask.shape, dtype=int)
    current = 0
    for start in zip(*np.nonzero(mask)):
        if labels[start]:
            continue
        current += 1
        stack = [start]
        labels[start] = current
        while stack:
            j, i = stack.pop()
            for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nj, ni = j + dj, i + di
                if 0 <= nj < mask.shape[0] and 0 <= ni < mask.shape[1]:
                    if mask[nj, ni] and not labels[nj, ni]:
                        labels[nj, ni] = current
                        stack.append((nj, ni))
    return current, labels


def _erode(mask: np.ndarray, steps: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(steps):
        out &= (
            np.roll(out, 1, 0) & np.roll(out, -1, 0)
            & np.roll(out, 1, 1) & np.roll(out, -1, 1)
        )
    return out


def test_mask_is_a_single_connected_hand(hand):
    _, grid = hand
    count, _ = _label(grid.mask)
    assert count == 1, f"půdorys se rozpadl na {count} částí"


def test_mask_has_no_isolated_pixels(hand):
    _, grid = hand
    m = grid.mask
    inner = m[1:-1, 1:-1]
    neighbours = m[:-2, 1:-1].astype(int) + m[2:, 1:-1] + m[1:-1, :-2] + m[1:-1, 2:]
    assert not (inner & (neighbours == 0)).any()


def test_area_is_physiologically_plausible(hand):
    _, grid = hand
    # an adult hand lying flat covers roughly 130-200 cm^2
    assert 80 <= grid.area_mm2 / 100 <= 250


def test_height_range(hand):
    _, grid = hand
    z = grid.Z[grid.mask]
    assert z.min() >= 0.0
    assert 12 <= z.max() <= 30, "maximální výška ruky musí být realistická"


def test_surface_rises_from_the_edge(hand):
    """The silhouette is the lowest part of the surface, and it is not a hole.

    The rolled edge rises steeply, so at 0.5 mm sampling the first inside pixel
    already sits a few millimetres up.  What matters is that height increases
    inwards and never falls back to the table inside the hand.
    """
    _, grid = hand
    interior = _erode(grid.mask, 4) & grid.mask
    assert grid.Z[interior].min() > 2.0

    boundary = grid.mask & ~_erode(grid.mask, 1)
    assert grid.Z[boundary].max() > grid.Z[boundary].min()
    assert grid.Z[boundary].min() < 0.5 * grid.Z.max()


def test_surface_has_no_holes(hand):
    """No interior pixel may drop back to the table: that would be a puncture."""
    _, grid = hand
    interior = _erode(grid.mask, 3)
    assert grid.Z[interior].min() > 1.0


def test_surface_is_continuous(hand):
    """Almost every neighbouring pair of samples is close in height.

    A handful of steep steps are expected and legitimate: where the webbing thins
    to a knife edge between two fingers, the raster records the cliff in one
    sample.  What must not happen is the surface being rough everywhere.
    """
    _, grid = hand
    z = np.where(grid.mask, grid.Z, np.nan)
    for axis, name, step in ((1, "x", grid.resolution), (0, "y", grid.resolution)):
        d = np.abs(np.diff(z, axis=axis))
        finite = np.isfinite(d)
        # a 70-degree real edge rises ~1.4 mm per 0.5 mm sample
        steep = (d > 3.0) & finite
        assert steep.sum() / finite.sum() < 1e-3, f"příliš mnoho skoků v {name}"
        assert np.nanpercentile(d, 99.9) < 4.0


def test_longitudinal_fall_towards_the_wrist(hand):
    """Along the middle finger's axis the knuckle end is higher than the wrist."""
    spec, grid = hand
    middle = next(f for f in spec.fingers if f.name == "middle")
    row = int(np.argmin(np.abs(grid.ys - middle.root[1])))
    line = grid.Z[row]
    wrist = line[int(np.argmin(np.abs(grid.xs - 0.0)))]
    knuckle = line[int(np.argmin(np.abs(grid.xs - 80.0)))]
    assert knuckle > wrist + 1.0


def test_webbing_keeps_the_gaps_high(hand):
    """Between two fingers the surface must not drop to the table."""
    spec, grid = hand
    for web in spec.webbing:
        mx = 0.5 * (web.a[0] + web.b[0])
        my = 0.5 * (web.a[1] + web.b[1])
        j = int(np.argmin(np.abs(grid.ys - my)))
        i = int(np.argmin(np.abs(grid.xs - mx)))
        z = grid.Z[j, i]
        assert z > 4.0, f"blána v ({mx:.0f}, {my:.0f}) je jen {z:.1f} mm vysoká"


def test_hand_is_not_clipped_by_the_domain(hand):
    _, grid = hand
    assert grid.mask[:, 0].sum() == 0 and grid.mask[:, -1].sum() == 0
    assert grid.mask[0, :].sum() == 0 and grid.mask[-1, :].sum() == 0


def test_build_is_deterministic(hand):
    spec, grid = hand
    again = build(spec)
    assert np.array_equal(grid.Z, again.Z)
    digest = hashlib.sha256(grid.Z.tobytes()).hexdigest()
    assert digest == hashlib.sha256(again.Z.tobytes()).hexdigest()


def test_gradient_is_mostly_finite_and_gentle(hand):
    _, grid = hand
    gx, gy = grid.gradient()
    inside = grid.mask & np.isfinite(gx) & np.isfinite(gy)
    assert inside.sum() > 0.9 * grid.mask.sum()
    assert np.nanmedian(np.hypot(gx, gy)) < 0.6


def test_curvature_separates_ridges_and_hollows(hand):
    _, grid = hand
    k = grid.curvature()
    assert np.isfinite(k[grid.mask]).all()
    assert k[grid.mask].max() > 0.01, "klouby musí být konvexní"
    assert k[grid.mask].min() < 0, "žlábky musí být konkávní"


def _with_orientation(spec, **kwargs):
    from ruka.geometry.spec import Orientation

    return type(spec)(
        **{**spec.__dict__, "orientation": Orientation(**kwargs)}
    )


def test_gravity_points_down_into_the_surface_when_flat():
    spec = _with_orientation(load(HANDS / "abstract_v1.yaml"), tilt_deg=0)
    grid = build(spec)
    gx, gy, gz = grid.gravity(spec.orientation)
    assert gz == pytest.approx(-1.0, abs=1e-9)
    assert gx == pytest.approx(0.0, abs=1e-9)


def test_tilt_sends_gravity_towards_the_fingertips():
    spec = load(HANDS / "abstract_v1.yaml")
    grid = build(spec)
    gx, _, gz = grid.gravity(spec.orientation)
    assert spec.orientation.tilt_deg > 0
    assert gx > 0, "při kladném sklonu musí spád mířit ke konečkům"
    assert gz < 0
