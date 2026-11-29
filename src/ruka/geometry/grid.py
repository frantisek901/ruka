"""Sampling grid: coordinates, masks, and differential operators on the height field."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ruka.geometry.spec import Domain


def _second_derivative(z: np.ndarray, mask: np.ndarray, h: float, axis: int) -> np.ndarray:
    """Second derivative along one axis, falling back to one-sided stencils.

    At the silhouette a central stencil would reach outside the hand and see the
    cliff down to the table; a one-sided stencil at least stays on the surface.
    """
    zf = np.roll(z, -1, axis=axis)
    zb = np.roll(z, 1, axis=axis)
    mf = np.roll(mask, -1, axis=axis)
    mb = np.roll(mask, 1, axis=axis)
    zff = np.roll(z, -2, axis=axis)
    zbb = np.roll(z, 2, axis=axis)
    mff = np.roll(mask, -2, axis=axis)
    mbb = np.roll(mask, 2, axis=axis)

    central = (zf - 2.0 * z + zb) / h**2
    forward = (zff - 2.0 * zf + z) / h**2      # uses i, i+1, i+2
    backward = (z - 2.0 * zb + zbb) / h**2     # uses i-2, i-1, i

    ok_central = mask & mf & mb
    ok_forward = mask & mf & mff
    ok_backward = mask & mb & mbb

    out = np.full(z.shape, np.nan)
    out = np.where(ok_central, central, out)
    out = np.where(~ok_central & ok_forward, forward, out)
    out = np.where(~ok_central & ~ok_forward & ok_backward, backward, out)
    return out


@dataclass(frozen=True)
class Grid:
    """A regular grid of sample points in millimetres.

    ``X`` and ``Y`` are ``(ny, nx)`` arrays of coordinates, ``Z`` is the height
    in millimetres relative to the table, and ``mask`` is True where the hand is.
    """

    domain: Domain
    X: np.ndarray
    Y: np.ndarray
    Z: np.ndarray
    mask: np.ndarray

    # ------------------------------------------------------------------ basic
    @property
    def resolution(self) -> float:
        return self.domain.resolution

    @property
    def shape(self) -> tuple[int, int]:
        return self.Z.shape

    @property
    def xs(self) -> np.ndarray:
        return self.X[0, :]

    @property
    def ys(self) -> np.ndarray:
        return self.Y[:, 0]

    @property
    def area_mm2(self) -> float:
        """Masked area, in mm squared."""
        return float(self.mask.sum()) * self.resolution**2

    # ------------------------------------------------------- differential ops
    def gradient(self) -> tuple[np.ndarray, np.ndarray]:
        """Slope of the surface along x and y (dimensionless, mm/mm).

        Computed with second-order central differences inside the mask and
        one-sided differences at the mask boundary, so a masked pixel never
        produces a spurious slope from the missing neighbour outside the hand.
        """
        h = self.resolution
        z = np.where(self.mask, self.Z, np.nan)
        gx = np.full_like(z, np.nan)
        gy = np.full_like(z, np.nan)

        l = np.roll(z, 1, axis=1)
        r = np.roll(z, -1, axis=1)
        u = np.roll(z, 1, axis=0)
        d = np.roll(z, -1, axis=0)
        # roll wraps around; blank the wrapped column/row explicitly
        l[:, 0] = np.nan
        r[:, -1] = np.nan
        u[0, :] = np.nan
        d[-1, :] = np.nan

        central_x = (r - l) / (2 * h)
        forward_x = (r - z) / h
        backward_x = (z - l) / h
        gx = np.where(
            np.isfinite(central_x),
            central_x,
            np.where(np.isfinite(forward_x), forward_x, backward_x),
        )

        central_y = (d - u) / (2 * h)
        forward_y = (d - z) / h
        backward_y = (z - u) / h
        gy = np.where(
            np.isfinite(central_y),
            central_y,
            np.where(np.isfinite(forward_y), forward_y, backward_y),
        )

        gx[~self.mask] = np.nan
        gy[~self.mask] = np.nan
        return gx, gy

    def slope(self) -> np.ndarray:
        """Magnitude of the surface gradient."""
        gx, gy = self.gradient()
        return np.hypot(gx, gy)

    def curvature(self) -> np.ndarray:
        """Mean curvature of the height field, 1/mm.

        For a surface :math:`z(x,y)` the mean curvature of the *surface* itself
        is :math:`(z_{xx} + z_{yy}) / (2(1+|\\nabla z|^2)^{3/2})`; this returns
        the small-slope form :math:`(z_{xx}+z_{yy})/2`, which is enough on a hand.

        Sign convention, which is easy to get backwards: a **ridge** -- a tendon,
        the back of a finger, a knuckle -- has :math:`z_{xx} < 0` across it, so it
        is *negative* here.  A **groove** or the hollow of the palm has
        :math:`z_{xx} > 0`, so it is *positive*.  Liquid is drawn towards the
        groove, i.e. towards positive curvature.
        """
        h = self.resolution
        m = self.mask
        z = np.where(m, self.Z, 0.0)
        zxx = _second_derivative(z, m, h, axis=1)
        zyy = _second_derivative(z, m, h, axis=0)
        out = 0.5 * (zxx + zyy)
        out[~m] = np.nan
        return out

    def to_index(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Nearest raster indices for world coordinates, clipped to the grid."""
        i = np.clip(np.round((np.asarray(x) - self.domain.x[0]) / self.resolution).astype(int),
                    0, self.shape[1] - 1)
        j = np.clip(np.round((np.asarray(y) - self.domain.y[0]) / self.resolution).astype(int),
                    0, self.shape[0] - 1)
        return j, i

    def lookup(self, field: np.ndarray, x, y) -> np.ndarray:
        """Sample a grid-sized array at world coordinates."""
        j, i = self.to_index(x, y)
        return field[j, i]

    def lookup_mask(self, x, y) -> np.ndarray:
        return self.lookup(self.mask, x, y)

    def value(self, x, y) -> np.ndarray:
        """Height at world coordinates."""
        return self.lookup(self.Z, x, y)

    def gravity(self, orientation) -> tuple[float, float, float]:
        """Gravity as a unit vector in hand coordinates.

        A hand lying flat on the table with ``tilt_deg = 0`` has world gravity
        pointing straight down into the surface, which in this coordinate system
        is ``(0, 0, -1)``.  Tipping the fingertips down rotates gravity towards
        ``+x``.
        """
        tilt = np.radians(orientation.tilt_deg)
        roll = np.radians(orientation.roll_deg)
        yaw = np.radians(orientation.yaw_deg)

        # world gravity, pointing down
        g = np.array([0.0, 0.0, -1.0])
        # rotate the hand under gravity = rotate -g by the hand orientation
        # tilt about y; positive tilt lowers the fingertips, i.e. the +x axis
        # of the hand goes down in the world
        cx, sx = np.cos(tilt), np.sin(tilt)
        ry = np.array([[cx, 0.0, sx], [0.0, 1.0, 0.0], [-sx, 0.0, cx]])
        # roll about x
        cy, sy = np.cos(roll), np.sin(roll)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cy, -sy], [0.0, sy, cy]])
        # yaw about z
        cz, sz = np.cos(yaw), np.sin(yaw)
        rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])

        rot = rz @ rx @ ry
        vec = rot.T @ g
        return (float(vec[0]), float(vec[1]), float(vec[2]))
