"""Tests for the contact-line physics shared by L1 and L2.

This module exists because L1 and L2 once had two different derivations of the
same barrier, which differed by a factor of four.  So the tests here do two
things: check the formulas against the geometry, and check that the force form
and the pressure form describe the same physical barrier.
"""

from __future__ import annotations

import numpy as np
import pytest

from ruka.flow import capillary


def test_patch_radius_is_the_chord_of_the_contact_circle():
    # at 90 degrees the contact patch is the full equator
    assert capillary.patch_radius_mm(4.0, 90.0) == pytest.approx(4.0)
    # at 75 degrees a little less
    assert capillary.patch_radius_mm(4.0, 75.0) == pytest.approx(4.0 * np.sin(np.radians(75)))
    # a perfectly non-wetting drop has no patch at all
    assert capillary.patch_radius_mm(4.0, 180.0) == pytest.approx(0.0, abs=1e-9)


def test_volume_of_a_hemisphere():
    """At 90 degrees the cap is exactly a hemisphere: V = 2/3 pi R^3."""
    assert capillary.drop_volume_mm3(3.0, 90.0) == pytest.approx(
        2.0 / 3.0 * np.pi * 27.0, rel=1e-9
    )


def test_volume_approaches_a_full_sphere_as_the_contact_angle_opens():
    small = capillary.drop_volume_mm3(3.0, 30.0)
    large = capillary.drop_volume_mm3(3.0, 170.0)
    assert small < large
    # at 170 degrees it is nearly the whole sphere, 4/3 pi R^3
    assert large == pytest.approx(4.0 / 3.0 * np.pi * 27.0, rel=0.02)


def test_drop_height_vanishes_for_a_flat_drop():
    assert capillary.drop_height_mm(4.0, 0.0) == pytest.approx(0.0)
    assert capillary.drop_height_mm(4.0, 90.0) == pytest.approx(4.0)


def test_retention_force_grows_with_hysteresis_and_size():
    base = capillary.retention_force_mn(3.0, 75.0, 0.4)
    assert capillary.retention_force_mn(3.0, 75.0, 0.8) == pytest.approx(2 * base)
    assert capillary.retention_force_mn(6.0, 75.0, 0.4) == pytest.approx(2 * base)


def test_force_and_pressure_describe_the_same_barrier():
    """The whole point of the module: one barrier, two units.

    Force divided by contact area must give the pressure form, for every drop
    size and contact angle.  If this ever fails, L1 and L2 have silently drifted
    apart again.
    """
    for radius in (1.0, 2.5, 4.0, 7.0):
        for angle in (45.0, 75.0, 110.0):
            force = capillary.retention_force_mn(radius, angle, 0.4)
            pressure = capillary.retention_pressure_kpa(radius, angle, 0.4)
            a = capillary.patch_radius_mm(radius, angle)
            area = np.pi * a * a
            assert force / area == pytest.approx(pressure, rel=1e-9)


def test_barrier_pressure_falls_as_the_drop_grows():
    """A bigger drop has a longer contact line relative to its area."""
    small = capillary.retention_pressure_kpa(2.0, 75.0, 0.4)
    big = capillary.retention_pressure_kpa(6.0, 75.0, 0.4)
    assert big < small
    assert small / big == pytest.approx(3.0, rel=1e-9)


@pytest.mark.parametrize(
    "slope_deg,theta_deg,expected_mm",
    [
        (15.0, 90.0, 4.1),
        (15.0, 60.0, 6.9),
        (30.0, 90.0, 3.0),
        (60.0, 90.0, 2.3),
        (90.0, 90.0, 2.1),
        (90.0, 60.0, 3.5),
    ],
)
def test_critical_radius_matches_the_table_in_docs(slope_deg, theta_deg, expected_mm):
    """The table in docs/fyzika.md must be what the code computes.

    If this fails, either the constants changed or the documentation went stale
    -- and the documentation is what a reader trusts before running anything.
    """
    from ruka.flow import capillary as cap

    lo, hi = 0.5, 15.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        weight = cap.drop_volume_mm3(mid, theta_deg) * 998 * 9.81 * 1e-9 * 1e3
        drive = weight * np.sin(np.radians(slope_deg))
        if drive > cap.retention_force_mn(mid, theta_deg, 0.4):
            hi = mid
        else:
            lo = mid
    assert hi == pytest.approx(expected_mm, abs=0.15)


def test_zero_contact_patch_is_rejected():
    """A contact angle of 180 degrees means the drop does not touch at all."""
    with pytest.raises(ValueError, match="nulový"):
        capillary.retention_pressure_kpa(0.0, 75.0, 0.4)


def test_zero_hysteresis_means_no_barrier():
    assert capillary.retention_force_mn(4.0, 75.0, 0.0) == pytest.approx(0.0)
    assert capillary.retention_pressure_kpa(4.0, 75.0, 0.0) == pytest.approx(0.0)
