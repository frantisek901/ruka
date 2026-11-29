"""Is the hand actually a hand?

The other hand tests check anatomy at the level of "the webbing is high" and
"the fingers are connected".  These check the numbers against anthropometric
references, because a hand with the right topology and the wrong proportions is
still the wrong hand -- and the simulation would quietly produce wrong paths on
it.

References are for the 50th percentile adult male; see docs/fyzika.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ruka.geometry import build, load

HANDS = Path(__file__).resolve().parents[1] / "hands"

#: Finger length relative to the middle finger, from anthropometric tables.
LENGTH_RATIOS = {
    "index": (0.88, 0.95),
    "middle": (1.0, 1.0),
    "ring": (0.90, 0.97),
    "little": (0.68, 0.78),
}


@pytest.fixture(scope="module")
def realistic():
    spec = load(HANDS / "realistic_v1.yaml")
    return spec, build(spec)


def _finger_length(spec, name: str) -> float:
    f = next(f for f in spec.fingers if f.name == name)
    return float(np.hypot(f.tip[0] - f.root[0], f.tip[1] - f.root[1]))


def test_hand_length_is_within_the_human_range(realistic):
    spec, grid = realistic
    middle = next(f for f in spec.fingers if f.name == "middle")
    wrist_edge = float(grid.xs[grid.mask.any(axis=0)].min())
    length = middle.tip[0] - wrist_edge
    # 185-195 mm from the wrist crease to the middle fingertip
    assert 180 <= length <= 200, f"délka ruky {length:.0f} mm je mimo rozsah"


def test_palm_width_is_within_the_human_range(realistic):
    """Palm width *without* the thumb: 80-90 mm."""
    _, grid = realistic
    rows = grid.mask.any(axis=1)
    # the palm is the part before the knuckles, roughly x < 85
    cols = np.where(grid.xs < 85)[0]
    sub = grid.mask[:, cols]
    ys = grid.ys[sub.any(axis=1)]
    width = float(ys.max() - ys.min())
    # the thumb base is already part of this window, so allow a little more
    assert 70 <= width <= 95, f"šířka dlaně {width:.0f} mm je mimo rozsah"


def test_total_span_including_the_thumb_is_realistic(realistic):
    """A spread hand spans 100-115 mm across, thumb included."""
    _, grid = realistic
    ys = grid.ys[grid.mask.any(axis=1)]
    span = float(ys.max() - ys.min())
    assert 95 <= span <= 125, f"celková šířka {span:.0f} mm je mimo rozsah"


@pytest.mark.parametrize("finger", list(LENGTH_RATIOS))
def test_finger_length_ratios_match_anthropometry(realistic, finger):
    spec, _ = realistic
    low, high = LENGTH_RATIOS[finger]
    ratio = _finger_length(spec, finger) / _finger_length(spec, "middle")
    assert low <= ratio <= high, f"poměr {finger}/middle = {ratio:.3f} je mimo rozsah"


def test_thumb_is_shorter_than_the_middle_finger_but_longer_than_the_little(
    realistic,
):
    spec, _ = realistic
    thumb = _finger_length(spec, "thumb")
    assert _finger_length(spec, "little") < thumb < _finger_length(spec, "middle")


@pytest.mark.parametrize("finger", ["index", "middle", "ring", "little"])
def test_finger_diameters_are_physiological(realistic, finger):
    spec, _ = realistic
    f = next(f for f in spec.fingers if f.name == finger)
    diameter = 2 * f.radius
    # 15-19 mm across at the proximal phalanx
    assert 13 <= diameter <= 21, f"{finger} má průměr {diameter:.1f} mm"


def test_thumb_is_the_thickest_finger(realistic):
    spec, _ = realistic
    radii = {f.name: f.radius for f in spec.fingers}
    assert radii["thumb"] == max(radii.values())


def test_hand_area_is_realistic(realistic):
    _, grid = realistic
    # 130-200 cm^2 for a hand lying flat
    assert 120 <= grid.area_mm2 / 100 <= 210


def test_maximum_height_is_realistic(realistic):
    _, grid = realistic
    # a relaxed hand on a table is 15-25 mm thick at the knuckles
    assert 14 <= grid.Z.max() <= 28


def test_fingers_get_thinner_towards_the_tip(realistic):
    spec, _ = realistic
    for f in spec.fingers:
        assert f.tip_radius < f.radius, f"{f.name} se nezužuje"


def test_knuckles_sit_above_the_palm_surface(realistic):
    """The knuckle line is the highest part of the back of the hand."""
    _, grid = realistic
    knuckle_band = (grid.xs > 78) & (grid.xs < 92)
    palm_band = (grid.xs > 30) & (grid.xs < 50)
    knuckle_max = float(np.nanmax(np.where(grid.mask[:, knuckle_band],
                                           grid.Z[:, knuckle_band], np.nan)))
    palm_max = float(np.nanmax(np.where(grid.mask[:, palm_band],
                                        grid.Z[:, palm_band], np.nan)))
    assert knuckle_max > palm_max
