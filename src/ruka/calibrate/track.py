"""Pull a drop's path out of a video of a real hand.

What this can and cannot do
---------------------------
A phone camera looking down at a hand, water on skin: the drop is a dark, shiny
blob against a moving, textured background.  It is not a solved problem.  This
module does the simplest thing that can work and then *shows you the result* so
you can decide whether it worked:

1. Convert each frame to greyscale and subtract a running background estimate.
2. The drop is the region that is both darker than the local skin and has a
   compact shape -- small area, high fill ratio.
3. Take the centroid of the best candidate as the drop's position.

The output is a :class:`Track` with a **per-frame confidence**.  Frames where
the tracker was unsure are marked, and a path that jumps more than a drop
diameter is flagged, because that is almost always a misdetection rather than a
fast drop.

If the confidence is poor, the honest answer is to trace the path by hand in a
video editor and feed the coordinates in, which is why :class:`Track` accepts
points directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Track:
    """The measured path of one drop, with what we know about its quality."""

    t_s: np.ndarray              # times, seconds
    x_mm: np.ndarray             # positions, millimetres
    y_mm: np.ndarray
    confidence: np.ndarray       # 0..1 per sample
    px_per_mm: float | None = None
    source: str = ""
    notes: str = ""
    flagged: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = len(self.t_s)
        for name in ("x_mm", "y_mm", "confidence"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"track: '{name}' má {len(getattr(self, name))} hodnot, t má {n}")

    def __len__(self) -> int:
        return len(self.t_s)

    @property
    def length_mm(self) -> float:
        if len(self) < 2:
            return 0.0
        d = np.hypot(np.diff(self.x_mm), np.diff(self.y_mm))
        return float(d.sum())

    @property
    def mean_confidence(self) -> float:
        return float(np.mean(self.confidence)) if len(self) else 0.0

    def resample(self, n: int = 200) -> "Track":
        """Linear resampling to ``n`` points, for comparing with a simulation."""
        if len(self) < 2:
            return self
        t = np.linspace(self.t_s[0], self.t_s[-1], n)
        return Track(
            t_s=t,
            x_mm=np.interp(t, self.t_s, self.x_mm),
            y_mm=np.interp(t, self.t_s, self.y_mm),
            confidence=np.interp(t, self.t_s, self.confidence),
            px_per_mm=self.px_per_mm,
            source=self.source,
            notes=self.notes,
        )

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as fh:
            fh.write("t_s,x_mm,y_mm,confidence\n")
            for t, x, y, c in zip(self.t_s, self.x_mm, self.y_mm, self.confidence):
                fh.write(f"{t:.6f},{x:.6f},{y:.6f},{c:.6f}\n")
        return path

    @classmethod
    def from_csv(cls, path: str | Path) -> "Track":
        """Read a track written by :meth:`to_csv`.

        Every failure mode a person will actually hit is turned into a message
        naming the file and what is wrong with it -- an empty file, a missing
        column, a header typo.  A traceback from ``genfromtxt`` says "list index
        out of range" and helps nobody.
        """
        path = Path(path)
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"trajektorii {path} nejde přečíst: {exc}") from exc

        if not raw.strip():
            raise ValueError(
                f"soubor {path} je prázdný; čekám hlavičku t_s,x_mm,y_mm,confidence"
            )

        try:
            data = np.genfromtxt(path, delimiter=",", names=True)
        except Exception as exc:  # noqa: BLE001 - genfromtxt raises several kinds
            raise ValueError(f"soubor {path} nejde načíst jako CSV: {exc}") from exc

        required = {"t_s", "x_mm", "y_mm", "confidence"}
        if data.size == 0 or data.dtype.names is None:
            raise ValueError(
                f"soubor {path} nemá žádná data; čekám hlavičku "
                "t_s,x_mm,y_mm,confidence a aspoň jeden řádek"
            )
        missing = required - set(data.dtype.names)
        if missing:
            raise ValueError(
                f"soubor {path} nemá sloupce {sorted(missing)}; "
                f"má {sorted(data.dtype.names)}"
            )

        try:
            return cls(
                t_s=np.atleast_1d(data["t_s"]),
                x_mm=np.atleast_1d(data["x_mm"]),
                y_mm=np.atleast_1d(data["y_mm"]),
                confidence=np.atleast_1d(data["confidence"]),
                source=str(path),
            )
        except ValueError as exc:
            raise ValueError(f"soubor {path}: {exc}") from exc


def _to_grey(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame, dtype=float)
    if arr.ndim == 2:
        out = arr
    else:
        out = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    if out.max() > 1.0:
        out = out / 255.0
    return out


def _box_blur(a: np.ndarray, size: int) -> np.ndarray:
    """Separable box blur via a summed-area table.

    Written out rather than pulled from scipy so the tracker has no dependency
    beyond numpy.  Padded by reflection so the border is not darkened.
    """
    if size <= 1:
        return a
    size = size if size % 2 == 1 else size + 1
    pad = size // 2
    padded = np.pad(a, pad, mode="reflect")

    # integral image, with a zero row and column so the corner is easy
    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1))
    integral[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)

    # window sum at every point, then divide by the window area
    h, w = a.shape
    total = (
        integral[size:size + h, size:size + w]
        - integral[0:h, size:size + w]
        - integral[size:size + h, 0:w]
        + integral[0:h, 0:w]
    )
    return total / (size * size)


def detect_drop(
    frame: np.ndarray,
    background: np.ndarray,
    min_area: int = 30,
    max_area: int = 4000,
) -> tuple[float, float, float]:
    """Find the most drop-like dark blob.  Returns ``(col, row, confidence)``.

    "Drop-like" means: darker than the background, connected, and roughly round
    (its area fills a good fraction of its bounding box).  A hair or a shadow is
    dark but long, so it fails the roundness test.
    """
    grey = _to_grey(frame)
    diff = background - grey                     # positive where darker = the drop
    if diff.max() <= 0:
        return float("nan"), float("nan"), 0.0

    threshold = 0.45 * diff.max()
    candidate = diff > threshold

    # flood fill the candidate regions, score each
    seen = np.zeros_like(candidate, dtype=bool)
    best = (0.0, float("nan"), float("nan"), 0.0)
    rows, cols = np.nonzero(candidate)
    for start in zip(rows, cols):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        pixels = []
        while stack:
            j, i = stack.pop()
            pixels.append((j, i))
            for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nj, ni = j + dj, i + di
                if (0 <= nj < candidate.shape[0] and 0 <= ni < candidate.shape[1]
                        and candidate[nj, ni] and not seen[nj, ni]):
                    seen[nj, ni] = True
                    stack.append((nj, ni))
        area = len(pixels)
        if not (min_area <= area <= max_area):
            continue
        js = np.array([p[0] for p in pixels])
        iss = np.array([p[1] for p in pixels])
        height = float(js.max() - js.min()) + 1.0
        width = float(iss.max() - iss.min()) + 1.0
        box_area = height * width
        fill = area / box_area
        roundness = min(height, width) / max(height, width)
        darkness = float(diff[js, iss].mean() / max(diff.max(), 1e-9))
        score = fill * roundness * darkness
        if score > best[0]:
            best = (score, float(iss.mean()), float(js.mean()), score)

    _, col, row, score = best
    return col, row, float(np.clip(score, 0.0, 1.0))


def track_from_frames(
    frames,
    fps: float,
    px_per_mm: float,
    background_frames: int = 5,
    min_area: int = 30,
    max_area: int = 4000,
    max_jump_mm: float = 12.0,
    source: str = "",
    origin_px: tuple[float, float] | None = None,
    edge_margin_px: float = 3.0,
) -> Track:
    """Track a drop through a sequence of frames.

    ``frames`` is anything iterable of images (a list, a generator from a video
    reader).  ``background_frames`` frames from the start are averaged to make
    the background; the drop should be placed after that.

    ``origin_px`` is the pixel that corresponds to hand position ``(0, 0)`` --
    the top-left corner of the frame by default.  Getting this wrong is easy and
    looks like a tracking failure: the path is fine, it is just offset.  If a
    detection lands within ``edge_margin_px`` of the frame border, it is treated
    as unreliable: the drop is never at the frame edge, and a detection there is
    almost always a lighting gradient or a lens-shadow.
    """
    if px_per_mm <= 0:
        raise ValueError("px_per_mm musí být kladné")

    times, xs, ys, conf = [], [], [], []
    background = None
    kept: list[np.ndarray] = []

    for k, frame in enumerate(frames):
        if k < background_frames:
            kept.append(_to_grey(frame))
            if len(kept) == background_frames:
                background = np.mean(kept, axis=0)
                background = _box_blur(background, 15)
            continue
        if background is None:
            background = _box_blur(_to_grey(frame), 15)

        col, row, c = detect_drop(frame, background, min_area, max_area)
        times.append(k / fps)

        if not (np.isfinite(col) and np.isfinite(row)):
            xs.append(np.nan)
            ys.append(np.nan)
            conf.append(0.0)
            continue

        # reject detections touching the frame border
        shape = _to_grey(frame).shape
        if (col < edge_margin_px or row < edge_margin_px
                or col > shape[1] - 1 - edge_margin_px
                or row > shape[0] - 1 - edge_margin_px):
            xs.append(np.nan)
            ys.append(np.nan)
            conf.append(0.0)
            continue

        # ``origin_px`` is the pixel where hand coordinates are (0, 0).  Image
        # rows grow downwards and hand y grows upwards, so the scale is applied
        # with opposite signs: (col - ox) and (oy - row) are in pixels of the
        # hand system, and both are divided by the same scale.
        ox, oy = origin_px if origin_px is not None else (0.0, 0.0)
        xs.append((col - ox) / px_per_mm)
        ys.append((oy - row) / px_per_mm)
        conf.append(c)

    t = np.array(times)
    x = np.array(xs)
    y = np.array(ys)
    c = np.array(conf)

    # flag frames where the drop jumped further than it plausibly could
    flagged: list[int] = []
    for k in range(1, len(x)):
        if not (np.isfinite(x[k]) and np.isfinite(x[k - 1])):
            flagged.append(k)
            continue
        if np.hypot(x[k] - x[k - 1], y[k] - y[k - 1]) > max_jump_mm:
            flagged.append(k)

    return Track(
        t_s=t, x_mm=x, y_mm=y, confidence=c, px_per_mm=px_per_mm,
        source=source,
        notes=f"pozadí z {background_frames} snímků, označeno {len(flagged)} skoků",
        flagged=flagged,
    )


def synthetic_frames(
    n_frames: int = 60,
    size: int = 200,
    path_fn=None,
    radius_px: float = 8.0,
    noise: float = 0.02,
    seed: int | None = None,
) -> list[np.ndarray]:
    """Frames with a dark disc moving along ``path_fn(t)``.  For the tests."""
    rng = np.random.default_rng(seed)
    if path_fn is None:
        def path_fn(f):
            return size * 0.3 + f * 1.5, size * 0.5

    yy, xx = np.mgrid[0:size, 0:size]
    frames = []
    for f in range(n_frames):
        img = 0.7 + rng.normal(0.0, noise, (size, size))
        if f >= 5:
            cx, cy = path_fn(f)
            disc = (xx - cx) ** 2 + (yy - cy) ** 2 < radius_px**2
            img[disc] -= 0.25
        frames.append(np.clip(img, 0.0, 1.0))
    return frames
