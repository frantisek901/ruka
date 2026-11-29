"""Compare a measured drop path with a simulated one.

The measured track and the simulated trace are different objects: one has time
and a confidence, the other has distance and an exit reason.  What they share is
a path in the plane, so that is what gets compared.

Two measures, because they fail differently:

* **Fréchet distance** -- the largest separation between the two paths when both
  are walked at their best-matching pace.  It answers "how far apart do these
  paths ever get", and it does *not* require the timing to agree.  That is the
  right question for calibration, because the simulation has a step count, not
  seconds.
* **Endpoint distance** and **heading difference** -- the crude checks a person
  would make by eye, kept because they are easy to interpret when they disagree
  with the Fréchet number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ruka.calibrate.track import Track
from ruka.flow.l0 import DropTrace


@dataclass(frozen=True)
class TrackComparison:
    """How far a simulated path is from a measured one."""

    frechet_mm: float
    endpoint_mm: float
    heading_deg: float
    length_ratio: float
    measured_length_mm: float
    simulated_length_mm: float
    #: Fraction of measured samples that were trusted enough to compare against.
    trusted_fraction: float

    def summary(self) -> str:
        return (
            f"Fréchet {self.frechet_mm:.1f} mm, konce {self.endpoint_mm:.1f} mm, "
            f"směr {self.heading_deg:.0f}°, délky {self.measured_length_mm:.0f} vs "
            f"{self.simulated_length_mm:.0f} mm"
        )


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Discrete Fréchet distance between two polylines.

    The usual dynamic program: ``d[i, j]`` is the smallest possible maximum
    separation for the prefixes ending at ``a[i]`` and ``b[j]``.  O(n*m) in time
    and memory, which is fine for a few hundred samples.
    """
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    if len(a) == 0 or len(b) == 0:
        return float("inf")

    distances = np.hypot(a[:, None, 0] - b[None, :, 0],
                         a[:, None, 1] - b[None, :, 1])
    n, m = distances.shape
    table = np.full((n, m), np.inf)
    table[0, 0] = distances[0, 0]
    for i in range(1, n):
        table[i, 0] = max(table[i - 1, 0], distances[i, 0])
    for j in range(1, m):
        table[0, j] = max(table[0, j - 1], distances[0, j])
    for i in range(1, n):
        for j in range(1, m):
            table[i, j] = max(
                min(table[i - 1, j], table[i - 1, j - 1], table[i, j - 1]),
                distances[i, j],
            )
    return float(table[-1, -1])


def _heading(points: np.ndarray) -> float:
    """Overall direction of a path, in radians."""
    if len(points) < 2:
        return float("nan")
    d = points[-1] - points[0]
    return float(np.arctan2(d[1], d[0]))


def _heading_difference(a: float, b: float) -> float:
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    diff = abs(a - b) % (2 * np.pi)
    diff = min(diff, 2 * np.pi - diff)
    return float(np.degrees(diff))


def compare_track(
    measured: Track,
    simulated: DropTrace | Track,
    min_confidence: float = 0.3,
    resample_n: int = 120,
) -> TrackComparison:
    """Compare a measurement with a simulation.

    Samples the tracker was unsure about are dropped before comparing: including
    a frame where the drop was not found would measure the tracker, not the
    model.
    """
    keep = measured.confidence >= min_confidence
    keep &= np.isfinite(measured.x_mm) & np.isfinite(measured.y_mm)
    if keep.sum() < 2:
        raise ValueError(
            "z měření zbylo méně než dva důvěryhodné vzorky; sniž min_confidence "
            "nebo zkontroluj trackování"
        )

    m_points = np.column_stack([measured.x_mm[keep], measured.y_mm[keep]])

    if isinstance(simulated, Track):
        s_points = np.column_stack([simulated.x_mm, simulated.y_mm])
    else:
        s_points = np.asarray(simulated.points, dtype=float)

    if len(s_points) < 2:
        raise ValueError("simulovaná dráha má méně než dva body")

    # resample both by arc length so the Fréchet number does not depend on how
    # densely each path happened to be sampled
    m_res = _resample_by_arclength(m_points, resample_n)
    s_res = _resample_by_arclength(s_points, resample_n)

    m_length = _path_length(m_points)
    s_length = _path_length(s_points)

    return TrackComparison(
        frechet_mm=frechet_distance(m_res, s_res),
        endpoint_mm=float(np.hypot(*(m_res[-1] - s_res[-1]))),
        heading_deg=_heading_difference(_heading(m_res), _heading(s_res)),
        length_ratio=(s_length / m_length) if m_length > 0 else float("inf"),
        measured_length_mm=m_length,
        simulated_length_mm=s_length,
        trusted_fraction=float(keep.mean()),
    )


def _path_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.hypot(*np.diff(points, axis=0).T).sum())


def _resample_by_arclength(points: np.ndarray, n: int) -> np.ndarray:
    """Resample a polyline to ``n`` points evenly spaced along its length."""
    if len(points) < 2:
        return np.repeat(points, n, axis=0)
    seg = np.hypot(*np.diff(points, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 0:
        return np.repeat(points[:1], n, axis=0)
    targets = np.linspace(0.0, total, n)
    return np.column_stack([
        np.interp(targets, cum, points[:, 0]),
        np.interp(targets, cum, points[:, 1]),
    ])
