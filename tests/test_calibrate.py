"""Tests for the calibration path: tracking a synthetic drop and comparing it.

Tracking a real drop in a phone video is not something a test can guarantee.
Tracking a synthetic disc that moves along a known line *is*, and that is what
these tests do -- so that when the real video gives a bad track, the tracker is
not the first suspect.
"""

from __future__ import annotations

import numpy as np
import pytest

from ruka.calibrate.compare import (
    compare_track,
    frechet_distance,
    _resample_by_arclength,
)
from ruka.calibrate.track import (
    Track,
    _box_blur,
    detect_drop,
    synthetic_frames,
    track_from_frames,
)
from ruka.flow.l0 import DropTrace, ExitReason


# ------------------------------------------------------------------ helpers
def test_box_blur_preserves_a_constant():
    const = np.full((20, 20), 3.0)
    assert np.allclose(_box_blur(const, 7), 3.0)


def test_box_blur_preserves_the_mean():
    rng = np.random.default_rng(1)
    a = rng.random((20, 20))
    assert _box_blur(a, 5).mean() == pytest.approx(a.mean(), abs=0.01)


def test_box_blur_smooths_noise():
    rng = np.random.default_rng(2)
    noisy = 0.5 + rng.normal(0, 0.1, (40, 40))
    assert _box_blur(noisy, 9).std() < 0.4 * noisy.std()


# ------------------------------------------------------------------ tracking
def test_tracker_follows_a_moving_disc():
    frames = synthetic_frames(n_frames=40, size=200, seed=1)
    track = track_from_frames(frames, fps=30, px_per_mm=10.0)

    assert len(track) == 35          # background frames are consumed first
    assert track.mean_confidence > 0.4
    # the synthetic drop moves 1.5 px per frame = 0.15 mm at 10 px/mm
    assert track.x_mm[-1] > track.x_mm[0] + 3.0
    # and it does not wander vertically
    assert np.nanstd(track.y_mm) < 0.5
    assert track.flagged == []


def test_tracker_measures_speed_at_the_right_scale():
    frames = synthetic_frames(n_frames=40, size=200, seed=1)
    track = track_from_frames(frames, fps=30, px_per_mm=10.0)
    # 34 intervals x 0.15 mm
    assert track.length_mm == pytest.approx(34 * 0.15, rel=0.1)


def test_tracker_flags_an_impossible_jump():
    """A drop does not teleport.  If the track jumps, say so instead of hiding it."""
    size = 120

    def jumping(f):
        return (size * 0.3, size * 0.5) if f < 20 else (size * 0.8, size * 0.5)

    frames = synthetic_frames(n_frames=30, size=size, path_fn=jumping, seed=2)
    # The jump is 60 px = 6 mm at 10 px/mm.  A drop on a hand moves a few mm
    # per frame at most, so 3 mm is a reasonable "impossible" threshold.
    track = track_from_frames(frames, fps=30, px_per_mm=10.0, max_jump_mm=3.0)
    assert track.flagged, "skok o 6 mm musí být označen"


def test_background_only_video_gives_no_track():
    frames = [np.full((80, 80), 0.7)] * 10
    track = track_from_frames(frames, fps=30, px_per_mm=10.0)
    assert len(track) == 5
    assert np.all(~np.isfinite(track.x_mm))
    assert track.mean_confidence == 0.0


def test_origin_px_places_the_hand_coordinates():
    """Getting the origin wrong looks like a tracking failure but is not.

    A frame 200 px square at 10 px/mm covers 20 mm; putting the hand origin at
    pixel (50, 150) means a detection at (60, 100) is at hand (1, 5) mm.
    """
    size = 200
    frames = synthetic_frames(n_frames=12, size=size, seed=8,
                              path_fn=lambda f: (60, 100))
    track = track_from_frames(frames, fps=30, px_per_mm=10.0,
                              origin_px=(50.0, 150.0))
    assert track.x_mm[0] == pytest.approx(1.0, abs=0.2)
    assert track.y_mm[0] == pytest.approx(5.0, abs=0.2)


def test_detections_at_the_frame_border_are_rejected():
    """A detection touching the frame edge is a lighting gradient, not the drop.

    Tested directly on the filter rather than through a whole synthetic video:
    the disc generator puts the centroid a few pixels in from the edge, so a
    video-level test would be measuring the generator, not the filter.
    """
    from ruka.calibrate.track import detect_drop

    background = np.full((100, 100), 0.7)
    frame = background.copy()
    # a large dark patch flush against the left edge, like a lens shadow
    frame[:, :6] -= 0.3
    col, row, conf = detect_drop(frame, background)
    # the detector finds *something*, which is why the border filter exists
    assert np.isfinite(col)

    # and the filter drops it
    def path_fn(f):
        return (3.0, 50.0)

    track = track_from_frames(
        synthetic_frames(n_frames=10, size=100, seed=9, path_fn=path_fn,
                         radius_px=2.0),
        fps=30, px_per_mm=10.0, edge_margin_px=8.0,
    )
    assert np.all(~np.isfinite(track.x_mm))
    assert track.mean_confidence == 0.0


def test_px_per_mm_must_be_positive():
    with pytest.raises(ValueError, match="px_per_mm"):
        track_from_frames([], fps=30, px_per_mm=0.0)


def test_detect_drop_rejects_a_long_thin_shape():
    """A hair is dark but long; the roundness test has to reject it."""
    background = np.full((100, 100), 0.7)
    frame = background.copy()
    frame[50, 10:90] -= 0.3          # a long dark line
    col, row, conf = detect_drop(frame, background)
    # either nothing found, or something that is not the whole line
    assert conf < 0.9


# ------------------------------------------------------------------ the track
def test_track_validates_lengths():
    with pytest.raises(ValueError, match="x_mm"):
        Track(t_s=np.zeros(3), x_mm=np.zeros(2), y_mm=np.zeros(3),
              confidence=np.zeros(3))


def test_track_roundtrip_through_csv(tmp_path):
    frames = synthetic_frames(n_frames=25, seed=3)
    track = track_from_frames(frames, fps=30, px_per_mm=10.0)
    path = track.to_csv(tmp_path / "t.csv")
    again = Track.from_csv(path)
    assert np.allclose(again.x_mm, track.x_mm, equal_nan=True)
    assert np.allclose(again.confidence, track.confidence)


def test_track_resample_keeps_the_endpoints():
    track = Track(t_s=np.arange(5.0), x_mm=np.arange(5.0), y_mm=np.zeros(5),
                  confidence=np.ones(5))
    coarse = track.resample(50)
    assert len(coarse) == 50
    assert coarse.x_mm[0] == track.x_mm[0]
    assert coarse.x_mm[-1] == track.x_mm[-1]


# -------------------------------------------------------------- Fréchet
def test_frechet_of_identical_paths_is_zero():
    a = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    assert frechet_distance(a, a) == pytest.approx(0.0)


def test_frechet_of_parallel_lines_is_their_separation():
    a = np.array([[0.0, 0.0], [10.0, 0.0]])
    b = np.array([[0.0, 2.0], [10.0, 2.0]])
    assert frechet_distance(a, b) == pytest.approx(2.0)


def test_frechet_is_symmetric():
    rng = np.random.default_rng(4)
    a = rng.random((12, 2))
    b = rng.random((9, 2))
    assert frechet_distance(a, b) == pytest.approx(frechet_distance(b, a))


def test_frechet_of_a_hairpin_is_large():
    straight = np.array([[0.0, 0.0], [10.0, 0.0]])
    detour = np.array([[0.0, 0.0], [5.0, 8.0], [10.0, 0.0]])
    assert frechet_distance(straight, detour) > 5.0


def test_resample_by_arclength_is_uniform():
    points = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 0.0]])
    resampled = _resample_by_arclength(points, 11)
    steps = np.diff(resampled[:, 0])
    assert np.allclose(steps, 1.0, atol=1e-9)


# ------------------------------------------------------------- comparison
def _track_from_points(points, confidence=1.0):
    pts = np.asarray(points, dtype=float)
    return Track(
        t_s=np.arange(len(pts), dtype=float),
        x_mm=pts[:, 0], y_mm=pts[:, 1],
        confidence=np.full(len(pts), confidence),
    )


def test_comparison_of_matching_paths_is_near_zero():
    track = _track_from_points([[0, 0], [5, 0], [10, 0]])
    sim = DropTrace(points=np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]]),
                    z=np.zeros(3), reason=ExitReason.EDGE, steps=2)
    result = compare_track(track, sim)
    assert result.frechet_mm < 0.1
    assert result.endpoint_mm < 0.1
    assert result.heading_deg < 1.0
    assert result.length_ratio == pytest.approx(1.0)


def test_comparison_detects_a_perpendicular_path():
    track = _track_from_points([[0, 0], [10, 0]])
    sim = DropTrace(points=np.array([[0.0, 0.0], [0.0, 10.0]]),
                    z=np.zeros(2), reason=ExitReason.EDGE, steps=1)
    result = compare_track(track, sim)
    assert result.heading_deg == pytest.approx(90.0, abs=1.0)
    assert result.frechet_mm > 5.0


def test_low_confidence_samples_are_dropped_before_comparing():
    points = np.array([[0, 0], [1, 0], [50, 50], [10, 0]])
    confidence = np.array([1.0, 1.0, 0.0, 1.0])
    track = Track(t_s=np.arange(4.0), x_mm=points[:, 0], y_mm=points[:, 1],
                  confidence=confidence)
    sim = DropTrace(points=np.array([[0.0, 0.0], [10.0, 0.0]]),
                    z=np.zeros(2), reason=ExitReason.EDGE, steps=1)
    result = compare_track(track, sim, min_confidence=0.3)
    assert result.trusted_fraction == pytest.approx(0.75)
    # the outlier at (50, 50) is gone, so the paths agree
    assert result.frechet_mm < 1.0


def test_comparison_refuses_a_track_with_no_trusted_samples():
    track = Track(t_s=np.arange(3.0), x_mm=np.array([0.0, 1.0, 2.0]),
                  y_mm=np.zeros(3), confidence=np.zeros(3))
    sim = DropTrace(points=np.array([[0.0, 0.0], [10.0, 0.0]]),
                    z=np.zeros(2), reason=ExitReason.EDGE, steps=1)
    with pytest.raises(ValueError, match="důvěryhodné"):
        compare_track(track, sim)


def test_comparison_accepts_a_simulated_track_object():
    measured = _track_from_points([[0, 0], [10, 0]])
    simulated = _track_from_points([[0, 1], [10, 1]])
    result = compare_track(measured, simulated)
    assert result.frechet_mm == pytest.approx(1.0)


# ------------------------------------------------------------- input errors
def test_reading_an_empty_csv_names_the_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="prázdný"):
        Track.from_csv(path)


def test_reading_a_csv_missing_a_column_says_which(tmp_path):
    path = tmp_path / "short.csv"
    path.write_text("t_s,x_mm\n0,1\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="confidence"):
        Track.from_csv(path)


def test_reading_a_missing_file_says_so(tmp_path):
    with pytest.raises(ValueError, match="nejde přečíst"):
        Track.from_csv(tmp_path / "nic.csv")


def test_reading_a_header_only_csv_says_it_has_no_data(tmp_path):
    path = tmp_path / "header.csv"
    path.write_text("t_s,x_mm,y_mm,confidence\n", encoding="utf-8")
    with pytest.raises(ValueError, match="žádná data"):
        Track.from_csv(path)
