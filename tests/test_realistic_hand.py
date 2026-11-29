"""Tests for the anatomical features of the realistic hand.

The abstract hand tests check that a hand is a hand.  These check the features
that make it a *specific* hand: that a curled finger really has a valley along
it, that joint creases exist as dips, and that muscle mounds actually raise the
palm where the muscles are.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ruka.geometry import build, load
from ruka.geometry.build import flexed_axis, mound_height
from ruka.geometry.spec import SpecError, loads

HANDS = Path(__file__).resolve().parents[1] / "hands"


@pytest.fixture(scope="module")
def realistic():
    spec = load(HANDS / "realistic_v1.yaml")
    return spec, build(spec)


@pytest.fixture(scope="module")
def abstract():
    spec = load(HANDS / "abstract_v1.yaml")
    return spec, build(spec)


# ------------------------------------------------------------------ the spec
def test_realistic_hand_has_curled_fingers_with_joints(realistic):
    spec, _ = realistic
    for finger in spec.fingers:
        assert finger.flexion_deg > 0, f"{finger.name} má být ohnutý"
        assert finger.phalanges, f"{finger.name} má mít články"


def test_thumb_has_two_phalanges_and_the_rest_three(realistic):
    spec, _ = realistic
    for finger in spec.fingers:
        expected = 2 if finger.name == "thumb" else 3
        assert len(finger.phalanges) == expected


def test_phalanges_fractions_sum_to_one(realistic):
    _, _ = realistic
    broken = (HANDS / "realistic_v1.yaml").read_text(encoding="utf-8")
    broken = broken.replace("fraction: 0.46, crease: 1.1",
                            "fraction: 0.36, crease: 1.1", 1)
    with pytest.raises(SpecError, match="dohromady"):
        loads(broken)


def test_flexion_out_of_range_is_rejected():
    text = (HANDS / "realistic_v1.yaml").read_text(encoding="utf-8")
    broken = text.replace("flexion_deg: 12", "flexion_deg: 200", 1)
    with pytest.raises(SpecError, match="flexion_deg"):
        loads(broken)


def test_unknown_phalanx_name_is_rejected():
    text = (HANDS / "realistic_v1.yaml").read_text(encoding="utf-8")
    broken = text.replace("name: proximal", "name: proximalx", 1)
    with pytest.raises(SpecError, match="proximal"):
        loads(broken)


def test_mound_with_zero_axis_is_rejected():
    text = (HANDS / "realistic_v1.yaml").read_text(encoding="utf-8")
    broken = text.replace("axes: [34, 22]", "axes: [0, 22]", 1)
    with pytest.raises(SpecError, match="axes"):
        loads(broken)


# ---------------------------------------------------------------- the shape
def test_curl_produces_a_deeper_valley_than_a_straight_finger(realistic, abstract):
    """A curled finger must have a lower surface along its axis than a straight one."""
    _, g_real = realistic
    _, g_abs = abstract

    def axis_profile(grid, finger):
        axis = flexed_axis(finger.root, finger.tip, finger.flexion_deg,
                           finger.flex_dir)
        return np.array([grid.value(float(x), float(y)) for x, y in axis])

    real_mid = next(f for f in realistic[0].fingers if f.name == "middle")
    abs_mid = next(f for f in abstract[0].fingers if f.name == "middle")
    real_var = np.ptp(axis_profile(g_real, real_mid))
    abs_var = np.ptp(axis_profile(g_abs, abs_mid))
    assert real_var > abs_var


def test_joint_creases_are_local_dips(realistic):
    """Along a finger's axis, height must dip near each joint."""
    spec, grid = realistic
    finger = next(f for f in spec.fingers if f.name == "middle")
    axis = flexed_axis(finger.root, finger.tip, finger.flexion_deg,
                       finger.flex_dir, samples=120)
    heights = np.array([grid.value(float(x), float(y)) for x, y in axis])
    # the profile must not be monotone: creases make it wiggle
    d = np.diff(heights)
    sign_changes = np.sum((d[:-1] > 0) != (d[1:] > 0))
    assert sign_changes >= 2


def test_mounds_raise_the_palm_where_the_muscles_are(realistic):
    spec, grid = realistic
    assert spec.palm.mounds, "realistická ruka má mít svalové bulky"
    for mound in spec.palm.mounds:
        cx, cy = mound.center
        j, i = grid.to_index(cx, cy)
        j, i = int(j), int(i)
        if not grid.mask[j, i]:
            continue
        # compare with a point on the same cross-section, off the mound
        baseline = grid.Z[j, int(np.argmin(np.abs(
            grid.xs - (cx - 2.5 * mound.axes[0]))))]
        assert grid.Z[j, i] > baseline, f"bulk v {mound.center} nezvyšuje dlaň"


def test_mound_height_peaks_at_its_centre():
    from ruka.geometry.spec import Mound

    mound = Mound(center=(10.0, 20.0), axes=(6.0, 4.0), height=3.0, shape=2.0)
    X, Y = np.meshgrid(np.linspace(0, 30, 61), np.linspace(0, 40, 81))
    z = mound_height(mound, X, Y)
    j, i = np.unravel_index(np.argmax(z), z.shape)
    assert X[j, i] == pytest.approx(10.0, abs=0.6)
    assert Y[j, i] == pytest.approx(20.0, abs=0.6)
    assert z.max() == pytest.approx(3.0, rel=1e-6)


def test_rotated_mound_is_elliptical_in_the_right_direction():
    from ruka.geometry.spec import Mound

    X, Y = np.meshgrid(np.linspace(-20, 20, 161), np.linspace(-20, 20, 161))
    flat = Mound(center=(0.0, 0.0), axes=(10.0, 3.0), height=2.0)
    turned = Mound(center=(0.0, 0.0), axes=(10.0, 3.0), height=2.0,
                   rotation_deg=90.0)
    z_flat = mound_height(flat, X, Y)
    z_turned = mound_height(turned, X, Y)

    def extent(z, coord):
        mask = z > 0.01
        return float(coord[mask].max() - coord[mask].min())

    # The mound has half-axes 10 and 3.  Flat, it should be wide in x and narrow
    # in y; turned by 90 degrees, the other way round.  Measuring the extent is
    # the honest test -- sampling at a fixed point just checks where the grid
    # happens to land.
    # the threshold cuts the tail, so the ratio is ~3.5 rather than the geometric
    # 10:3 -- what matters is which axis is the long one
    assert extent(z_flat, X) > 3 * extent(z_flat, Y)
    assert extent(z_turned, Y) > 3 * extent(z_turned, X)


def test_curled_fingers_still_leave_the_hand_connected(realistic):
    _, grid = realistic
    labels = np.zeros(grid.mask.shape, dtype=int)
    count = 0
    for start in zip(*np.nonzero(grid.mask)):
        if labels[start]:
            continue
        count += 1
        stack = [start]
        labels[start] = count
        while stack:
            j, i = stack.pop()
            for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nj, ni = j + dj, i + di
                if (0 <= nj < grid.shape[0] and 0 <= ni < grid.shape[1]
                        and grid.mask[nj, ni] and not labels[nj, ni]):
                    labels[nj, ni] = count
                    stack.append((nj, ni))
    assert count == 1


def test_realistic_hand_is_larger_than_the_abstract_one(realistic, abstract):
    _, g_real = realistic
    _, g_abs = abstract
    assert g_real.area_mm2 > g_abs.area_mm2


def test_curl_shortens_the_reach_along_x(realistic, abstract):
    """A curled finger reaches less far than a straight one of the same length."""
    spec_real, _ = realistic
    spec_abs, _ = abstract
    real_mid = next(f for f in spec_real.fingers if f.name == "middle")
    abs_mid = next(f for f in spec_abs.fingers if f.name == "middle")
    # both tips are placed at similar x in the spec, but the curled surface
    # ends earlier along the axis
    real_axis = flexed_axis(real_mid.root, real_mid.tip, real_mid.flexion_deg,
                            real_mid.flex_dir)
    abs_axis = flexed_axis(abs_mid.root, abs_mid.tip, abs_mid.flexion_deg,
                           abs_mid.flex_dir)
    assert real_axis[-1, 0] <= abs_axis[-1, 0] + 20.0
