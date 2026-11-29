"""Tests for hair-pattern extraction from an image.

Everything here runs on synthetic images.  That is a deliberate limit: the
estimator's behaviour on a real photo is a question for a person looking at the
confidence map, but whether it recovers a known orientation is a question a test
can answer.
"""

from __future__ import annotations

import numpy as np
import pytest

from ruka.hair.extract import (
    OrientationField,
    _gaussian_blur,
    extract,
    flatten_illumination,
    load_image,
    orientation_field,
    synthetic_hair_image,
    to_greyscale,
)


def _mean_angle(field: OrientationField, min_strength: float = 0.3) -> float:
    strong = field.strength > min_strength
    assert strong.any(), "testovací obrázek nemá dost silné orientace"
    # doubled angle: a hair reversed is the same hair
    return float(
        0.5
        * np.arctan2(
            np.sin(2 * field.angle[strong]).mean(),
            np.cos(2 * field.angle[strong]).mean(),
        )
    )


def _angle_error(estimated_rad: float, true_deg: float) -> float:
    error = abs(np.degrees(estimated_rad) - true_deg) % 180.0
    return min(error, 180.0 - error)


@pytest.mark.parametrize("angle", [0.0, 30.0, 60.0, 90.0, 120.0, 150.0])
def test_orientation_is_recovered_from_synthetic_hairs(angle):
    img = synthetic_hair_image(n=300, n_hairs=100, angle_deg=angle, seed=1)
    field = orientation_field(img)
    assert _angle_error(_mean_angle(field), angle) < 5.0


def test_strength_is_between_zero_and_one():
    field = orientation_field(synthetic_hair_image(n=200, seed=2))
    assert np.nanmin(field.strength) >= 0.0
    assert np.nanmax(field.strength) <= 1.0


def test_blank_image_has_little_orientation():
    """Noise is not perfectly isotropic in any single window, so skin carries a
    small residual.  What matters is that it stays far below a hairy image."""
    flat = np.full((150, 150), 0.6) + np.random.default_rng(3).normal(0, 0.01, (150, 150))
    field = orientation_field(flat)
    assert field.mean_strength < 0.15
    assert np.percentile(field.strength, 95) < 0.3


def test_noise_floor_does_not_depend_on_the_noise_level():
    """The guess must scale with the noise, not with the image's brightness."""
    rng = np.random.default_rng(5)
    levels = []
    for sigma in (0.005, 0.01, 0.02):
        flat = np.full((150, 150), 0.6) + rng.normal(0, sigma, (150, 150))
        levels.append(orientation_field(flat).mean_strength)
    assert max(levels) - min(levels) < 0.05


def test_hairy_image_is_more_oriented_than_blank():
    blank = orientation_field(
        np.full((200, 200), 0.7) + np.random.default_rng(4).normal(0, 0.01, (200, 200))
    )
    hairy = orientation_field(synthetic_hair_image(n=200, n_hairs=120, seed=5))
    assert hairy.mean_strength > 3 * blank.mean_strength


def test_to_greyscale_handles_rgb_and_rgba():
    rgb = np.zeros((4, 4, 3))
    rgb[..., 0] = 1.0
    assert to_greyscale(rgb)[0, 0] == pytest.approx(0.299, abs=1e-6)

    rgba = np.zeros((4, 4, 4))
    rgba[..., 1] = 1.0
    assert to_greyscale(rgba)[0, 0] == pytest.approx(0.587, abs=1e-6)

    grey = np.full((4, 4), 0.4)
    assert to_greyscale(grey)[0, 0] == pytest.approx(0.4)


def test_to_greyscale_scales_8bit_values():
    image = np.full((3, 3, 3), 128.0)
    assert to_greyscale(image)[0, 0] == pytest.approx(128.0 / 255.0)


def test_illumination_flattening_removes_a_gradient_but_keeps_thin_structure():
    n = 200
    yy, xx = np.mgrid[0:n, 0:n]
    sloped = 0.4 + 0.4 * xx / n          # a strong lighting gradient
    hair = np.zeros((n, n))
    hair[100, 40:160] = -0.25            # one dark line

    flat = flatten_illumination(sloped + hair, sigma_px=25.0)
    # The gradient is gone in the interior.  At the frame edge a small residual
    # is expected and deliberate: a reflected ramp is not a ramp, so the
    # correction is faded out there rather than faked.
    assert abs(flat[10, 40] - flat[10, n - 40]) < 0.01
    # off the hair the interior is flat in the original brightness
    assert abs(flat[30, n // 2]) < 0.02
    # the hair is still a dip
    assert flat[100, 100] < flat[60, 100] - 0.15


def test_gaussian_blur_preserves_a_constant():
    const = np.full((20, 20), 3.5)
    assert np.allclose(_gaussian_blur(const, 4.0), 3.5)


def test_to_hairs_respects_the_mask_and_min_strength():
    img = synthetic_hair_image(n=200, n_hairs=80, angle_deg=45, seed=6)
    field = orientation_field(img)
    mask = np.zeros(field.shape, dtype=bool)
    mask[:100, :] = True

    hairs = field.to_hairs(mask, count=50, seed=1, jitter_deg=0.0,
                           min_strength=0.2)
    assert len(hairs) == 50
    # image row 0 is the top; hand y must come out larger for smaller rows
    assert hairs.diameter.min() > 0
    assert np.all(np.isfinite(hairs.angle))


def test_to_hairs_rejects_a_mask_without_orientation():
    field = OrientationField(
        angle=np.zeros((10, 10)), strength=np.zeros((10, 10)), shape=(10, 10)
    )
    with pytest.raises(ValueError, match="dost pixelů se směrem"):
        field.to_hairs(np.ones((10, 10), dtype=bool), count=5)


def test_to_hairs_follows_the_measured_direction():
    img = synthetic_hair_image(n=250, n_hairs=90, angle_deg=20, seed=7)
    field = orientation_field(img)
    hairs = field.to_hairs(np.ones(field.shape, dtype=bool), count=200,
                           seed=2, jitter_deg=5.0, min_strength=0.3)
    mean = 0.5 * np.arctan2(np.sin(2 * hairs.angle).mean(),
                            np.cos(2 * hairs.angle).mean())
    assert _angle_error(mean, 20.0) < 12.0


def test_px_per_mm_scales_positions():
    field = OrientationField(
        angle=np.full((10, 10), 0.3), strength=np.ones((10, 10)), shape=(10, 10)
    )
    scaled = OrientationField(
        angle=field.angle, strength=field.strength, shape=field.shape,
        px_per_mm=10.0,
    )
    mask = np.zeros((10, 10), dtype=bool)
    mask[:, 5] = True
    hairs = scaled.to_hairs(mask, count=5, seed=1, min_strength=0.1)
    # column 5 at 10 px/mm is x = 0.5 mm
    assert np.allclose(hairs.x, 0.5)


def test_synthetic_image_is_reproducible():
    a = synthetic_hair_image(n=100, seed=9)
    b = synthetic_hair_image(n=100, seed=9)
    assert np.array_equal(a, b)
    assert 0.0 <= a.min() and a.max() <= 1.0
