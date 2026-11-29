"""Get a hair pattern out of a photograph of the back of a hand.

The honest summary: this works on synthetic images and will partly work on real
ones.  Hair is thin, low-contrast, and lies on skin that has its own texture; no
amount of clever filtering turns a phone photo into a clean vector field.  So the
module is built to fail *informatively*: it produces an orientation field and a
confidence map, and it tells you where the confidence is low so a human can draw
over that part by hand.

The method
----------
1. Convert to greyscale and normalise illumination (hairs are darker than skin,
   but so is a shadow).
2. For each pixel, take the **structure tensor** over a small window: the
   eigenvectors of the smoothed gradient-covariance matrix give the dominant
   local orientation, and the eigenvalue ratio gives how strongly oriented the
   texture is.  This is the standard tool for estimating orientation fields, and
   it is the right one because it is invariant to contrast.
3. Threshold on the eigenvalue ratio: skin has no orientation, hair does.
4. Sample that field at hair positions -- either random positions with the local
   measured direction, or positions found by thresholding the response.

What is *not* done
------------------
No skeletonisation, no line tracing, no per-hair segmentation.  Those exist and
are tempting, and they are wrong for this project: what the simulation needs is a
density and a direction field, not a list of polylines.  Trying to recover
individual hairs from a phone photo would produce a hundred hand-drawn lines and
a false sense of precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ruka.hair.field import HairField


@dataclass(frozen=True)
class OrientationField:
    """Local hair orientation on an image, with a confidence in it.

    ``angle`` is in radians measured from +x in image coordinates (x right,
    y down).  ``strength`` is between 0 and 1: near 0 means "no preferred
    direction here", near 1 means "clearly oriented texture".
    """

    angle: np.ndarray
    strength: np.ndarray
    shape: tuple[int, int]
    #: How many image pixels correspond to one millimetre of skin.
    px_per_mm: float | None = None

    @property
    def mean_strength(self) -> float:
        return float(np.nanmean(self.strength))

    def to_hairs(
        self,
        mask: np.ndarray,
        count: int,
        seed: int | None = None,
        jitter_deg: float = 12.0,
        min_strength: float = 0.25,
        length_mm: float = 7.0,
        diameter_mm: float = 0.08,
        origin_mm: tuple[float, float] = (0.0, 0.0),
    ) -> HairField:
        """Sample the field at random skin positions inside ``mask``.

        Positions are rejected where the field is too weak to trust; a hair placed
        at random orientation on unoriented skin is worse than no hair, because it
        looks like data.
        """
        rng = np.random.default_rng(seed)
        rows, cols = np.nonzero(mask & (self.strength >= min_strength))
        if len(rows) == 0:
            raise ValueError(
                f"v masce není dost pixelů se směrem (strength >= {min_strength}); "
                "sniž min_strength nebo zkontroluj kontrast fotky"
            )

        pick = rng.integers(0, len(rows), size=count)
        rr = rows[pick]
        cc = cols[pick]

        angle = self.angle[rr, cc] + np.radians(
            rng.normal(0.0, jitter_deg, size=count)
        )

        ppm = self.px_per_mm or 1.0
        x = origin_mm[0] + cc / ppm
        # image y grows downwards; hand coordinates grow upwards
        y = origin_mm[1] - rr / ppm

        return HairField(
            x=x,
            y=y,
            angle=angle,
            length=np.full(count, length_mm),
            diameter=np.full(count, diameter_mm),
            stiffness=np.full(count, 1.0),
        )


def to_greyscale(image: np.ndarray) -> np.ndarray:
    """RGB or RGBA to float greyscale in 0..1."""
    arr = np.asarray(image, dtype=float)
    if arr.ndim == 2:
        out = arr
    elif arr.shape[2] >= 3:
        out = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    else:
        out = arr[..., 0]
    if out.max() > 1.0:
        out = out / 255.0
    return out


def flatten_illumination(grey: np.ndarray, sigma_px: float = 25.0) -> np.ndarray:
    """Remove slow brightness variation, keeping thin dark structure (the hairs).

    Subtracting a heavily blurred copy is the cheapest way to do this and works
    well: a hand's lighting varies over centimetres, a hair is a fraction of a
    millimetre wide in the image.
    """
    blurred = _gaussian_blur(grey, sigma_px)

    # Reflect padding leaves a residual slope at the frame edge, because a
    # reflected ramp is not a ramp.  Fading the correction out near the border
    # keeps the interior clean and marks the border as less trustworthy, which
    # is honest: that is where a photo has lens shading anyway.
    h, w = grey.shape
    taper = np.ones_like(grey)
    margin = max(1, int(0.6 * sigma_px))
    ramp = np.linspace(0.0, 1.0, min(margin, h // 2), endpoint=False)
    taper[: len(ramp), :] *= ramp[:, None]
    taper[-len(ramp):, :] *= ramp[::-1, None]
    taper[:, : len(ramp)] *= ramp[None, :]
    taper[:, -len(ramp):] *= ramp[::-1][None, :]
    return (grey - blurred) * taper


def _gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _convolve1d(a: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    pad = len(k) // 2
    widths = [(0, 0), (0, 0)]
    widths[axis] = (pad, pad)
    padded = np.pad(a, widths, mode="reflect")
    out = np.zeros_like(a)
    for i, w in enumerate(k):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + a.shape[axis])
        out += w * padded[tuple(sl)]
    return out


def _noise_floor(gx: np.ndarray, gy: np.ndarray, sigma_tensor: float) -> float:
    """Eigenvalue ratio that pure noise of this image produces.

    Half the *median* of the raw ratio, taken over the whole frame.  The median
    is robust to the hairs: they are a small minority of pixels, and even if they
    were not, the floor only ever makes the estimator more conservative.
    """
    jxx = _gaussian_blur(gx * gx, sigma_tensor)
    jyy = _gaussian_blur(gy * gy, sigma_tensor)
    jxy = _gaussian_blur(gx * gy, sigma_tensor)
    half_trace = 0.5 * (jxx + jyy)
    diff = 0.5 * (jxx - jyy)
    root = np.sqrt(diff * diff + jxy * jxy)
    ratio = np.where(half_trace > 1e-12, root / half_trace, 0.0)
    return float(np.clip(0.5 * np.median(ratio), 0.0, 0.9))


def _gaussian_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return a
    k = _gaussian_kernel(sigma)
    return _convolve1d(_convolve1d(a, k, 0), k, 1)


def orientation_field(
    image: np.ndarray,
    sigma_grad: float = 1.0,
    sigma_tensor: float = 6.0,
) -> OrientationField:
    """Estimate the local hair direction with the structure tensor.

    The tensor is

    .. math::

        J = \\begin{pmatrix} \\overline{g_x^2} & \\overline{g_x g_y} \\\\
                             \\overline{g_x g_y} & \\overline{g_y^2} \\end{pmatrix}

    with the averages taken over a Gaussian window ``sigma_tensor``.  The
    eigenvector of the *smaller* eigenvalue is the direction along which the image
    varies least -- which is along the hair.  The eigenvalue ratio says how
    strongly that is true.
    """
    grey = to_greyscale(image)
    flat = flatten_illumination(grey)

    gy, gx = np.gradient(_gaussian_blur(flat, sigma_grad))

    jxx = _gaussian_blur(gx * gx, sigma_tensor)
    jxy = _gaussian_blur(gx * gy, sigma_tensor)
    jyy = _gaussian_blur(gy * gy, sigma_tensor)

    # eigenvalues of a symmetric 2x2: (trace/2) +/- sqrt(((a-d)/2)^2 + b^2)
    half_trace = 0.5 * (jxx + jyy)
    diff = 0.5 * (jxx - jyy)
    root = np.sqrt(diff * diff + jxy * jxy)
    major = half_trace + root
    minor = half_trace - root

    # the direction of least variation, which runs along the hair
    # eigenvector for `minor`: (-jxy, major - jxx) normalised, with care when
    # the matrix is already diagonal
    angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + 0.5 * np.pi

    denominator = major + minor
    raw = np.where(denominator > 1e-12, (major - minor) / denominator, 0.0)

    # Pure noise has a non-zero eigenvalue ratio: the tensor of white noise is
    # isotropic in expectation but not in any single window, so blank skin comes
    # out around 0.1 rather than 0.  Subtracting that floor is what makes
    # "strength" mean "oriented compared to noise" instead of "has pixel values".
    noise_floor = _noise_floor(gx, gy, sigma_tensor)
    strength = (raw - noise_floor) / max(1.0 - noise_floor, 1e-9)
    strength = np.clip(strength, 0.0, 1.0)

    return OrientationField(angle=angle, strength=strength, shape=grey.shape)


def load_image(path: str | Path) -> np.ndarray:
    """Read an image with matplotlib's reader, so no extra dependency is needed."""
    import matplotlib.image as mpimg

    return mpimg.imread(str(path))


def extract(
    path: str | Path,
    px_per_mm: float | None = None,
    min_strength: float = 0.25,
) -> OrientationField:
    """Read an image and return its hair orientation field."""
    image = load_image(path)
    field = orientation_field(image)
    if px_per_mm is not None:
        field = OrientationField(
            angle=field.angle, strength=field.strength, shape=field.shape,
            px_per_mm=px_per_mm,
        )
    return field


def synthetic_hair_image(
    n: int = 400,
    n_hairs: int = 60,
    angle_deg: float = 30.0,
    noise: float = 0.04,
    seed: int | None = None,
) -> np.ndarray:
    """A test image: dark straight lines on a noisy grey background.

    Used by the tests, and useful for checking that the estimator behaves as
    expected without needing a photograph or a person.
    """
    rng = np.random.default_rng(seed)
    img = np.full((n, n), 0.75) + rng.normal(0.0, noise, (n, n))
    img += _gaussian_blur(rng.normal(0.0, 0.06, (n, n)), 30)   # lighting gradient

    theta = np.radians(angle_deg)
    dx, dy = np.cos(theta), np.sin(theta)
    for _ in range(n_hairs):
        cx, cy = rng.uniform(0, n, 2)
        length = rng.uniform(n * 0.05, n * 0.15)
        darkness = rng.uniform(0.15, 0.30)
        for t in np.linspace(-0.5, 0.5, int(length * 3)):
            x = cx + t * length * dx
            y = cy + t * length * dy
            if 0 <= x < n - 1 and 0 <= y < n - 1:
                i, j = int(y), int(x)
                img[i, j] -= darkness
                img[i, j + 1] -= darkness * 0.5
    return np.clip(img, 0.0, 1.0)
