"""Contact-line physics shared by every model level.

L1 and L2 both need to know how hard the contact line holds a drop.  If each of
them derives that from scratch, they end up with expressions that differ by a
constant factor -- and then a comparison between the models cannot distinguish
"the models disagree about the physics" from "I wrote the same formula twice
with different algebra".  One derivation, two ways of expressing it, is the only
way a comparison means anything.

The derivation
--------------
A drop of radius :math:`R` and contact angle :math:`\\theta` has a contact patch
of radius :math:`a = R\\sin\\theta`.  The contact line is a circle of length
:math:`2\\pi a`.  When the line is about to move, part of it advances and part
recedes; the net retention integrated around the patch is

.. math::

    F_{\\text{ret}} = \\gamma \\oint (\\cos\\theta_r - \\cos\\theta_a)\\,\\hat{n}\\,dl
                    = \\gamma\\,\\pi a\\,\\Delta\\cos\\theta

where the factor :math:`\\pi` rather than 2 comes from integrating the component
along the direction of motion around a semicircle.  Expressing the same thing as
a *pressure* over the contact area :math:`\\pi a^2` gives

.. math::

    \\Delta P = \\frac{F_{\\text{ret}}}{\\pi a^2}
              = \\frac{\\gamma\\,\\Delta\\cos\\theta}{a}

Both forms are in this module, so L1 and L2 use the same physics and a difference
between them is a difference of *model*, not of arithmetic.

The earlier version of this code used :math:`w = 2a` in L1 and
:math:`2\\gamma/h` in L2.  Those differ by a factor of order :math:`\\sin\\theta`,
which is invisible far from the threshold and decisive right at it -- exactly
where the interesting questions live.
"""

from __future__ import annotations

import numpy as np

#: Surface tension of water at 20 C, in mN/mm (== N/m).
GAMMA = 0.072


def patch_radius_mm(radius_mm: float, contact_angle_deg: float) -> float:
    """Radius of the contact patch: :math:`a = R \\sin\\theta`."""
    return radius_mm * float(np.sin(np.radians(contact_angle_deg)))


def retention_force_mn(
    radius_mm: float, contact_angle_deg: float, hysteresis: float
) -> float:
    """Contact-line retention force, in millinewtons.

    With :math:`\\gamma` in mN/mm and lengths in mm the result is directly in mN.
    """
    a = patch_radius_mm(radius_mm, contact_angle_deg)
    return float(GAMMA * np.pi * a * hysteresis)


def retention_pressure_kpa(
    radius_mm: float, contact_angle_deg: float, hysteresis: float
) -> float:
    """The same barrier as a pressure over the contact patch, in kPa.

    ``kPa`` is ``mN/mm^2``, and :math:`F / (\\pi a^2)` is exactly that.
    """
    a = patch_radius_mm(radius_mm, contact_angle_deg)
    if a <= 1e-9:
        raise ValueError(
            "kontaktní plocha má nulový poloměr; úhel 180 stupňů znamená, že se "
            "kapka povrchu vůbec nedotýká, což není kapka na ruce"
        )
    return float(GAMMA * hysteresis / a)


def drop_volume_mm3(radius_mm: float, contact_angle_deg: float) -> float:
    """Volume of the spherical cap a drop of this size forms on a plane."""
    theta = np.radians(contact_angle_deg)
    return float(
        np.pi / 3 * radius_mm**3 * (2 + np.cos(theta)) * (1 - np.cos(theta)) ** 2
    )


def drop_height_mm(radius_mm: float, contact_angle_deg: float) -> float:
    """Height of the cap: :math:`h = R(1 - \\cos\\theta)`."""
    return float(radius_mm * (1.0 - np.cos(np.radians(contact_angle_deg))))
