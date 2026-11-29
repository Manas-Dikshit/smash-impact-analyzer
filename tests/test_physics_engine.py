import numpy as np
import pytest

from src.court_calibration import Calibration
from src.physics_engine import (estimate_speed_metrics, fit_window_velocity, frame_dt,
                                is_window_reliable, kmh_to_ms, ms_to_kmh, pixel_distance,
                                pixel_velocity)


def test_pixel_distance_and_velocity():
    assert pixel_distance((0, 0), (3, 4)) == pytest.approx(5.0)
    # 50 px in 3 frames at 30 fps = 0.1 s -> 500 px/s
    assert pixel_velocity((0, 0), (30, 40), 0, 3, 30) == pytest.approx(500.0)
    assert frame_dt(10, 40, 60) == pytest.approx(0.5)


def test_unit_conversion_roundtrip():
    assert ms_to_kmh(10) == pytest.approx(36.0)
    assert kmh_to_ms(36) == pytest.approx(10.0)
    assert kmh_to_ms(ms_to_kmh(55.5)) == pytest.approx(55.5)
    assert ms_to_kmh(None) is None


def test_window_fit_recovers_velocity_exactly():
    frames = np.arange(10, 15)
    t = frames / 120.0
    xy = np.c_[100 + 600 * t, 50 + 800 * t]          # known v = (600, 800) -> 1000 px/s
    fit = fit_window_velocity(frames, xy, 120.0)
    assert fit.speed == pytest.approx(1000.0, rel=1e-9)
    assert fit.rms == pytest.approx(0.0, abs=1e-9)
    assert is_window_reliable(fit)


def test_noisy_nonlinear_window_is_rejected():
    frames = np.arange(5)
    xy = np.array([[0, 0], [50, 40], [5, 80], [60, 10], [0, 90]], float)
    assert not is_window_reliable(fit_window_velocity(frames, xy, 60.0))


def _synthetic_track(v0=3000.0, decay=0.95, fps=120.0, n=20, start=30):
    """Constant-decay flight starting at `start`; returns frames, xy, true speed at start."""
    frames, xy, pos, v = [], [], np.array([100.0, 100.0]), v0 / fps
    for k in range(n):
        frames.append(start + k); xy.append(pos.copy())
        pos = pos + np.array([0.8, 0.6]) * v
        v *= decay
    return np.array(frames), np.array(xy), v0


def test_post_impact_speed_is_multi_frame_and_not_above_true_peak():
    fr, xy, v0 = _synthetic_track()
    m = estimate_speed_metrics(fr, xy, 120.0, impact_frame=30, calibration=None)
    assert m.reliable and m.unit == "px/s"
    assert m.post_impact_speed <= v0 * 1.001          # never inflated by noise
    assert m.post_impact_speed > 0.80 * v0            # but close to the true initial speed
    assert m.acceleration is not None and m.acceleration < 0   # drag decelerates
    assert m.post_speed_kmh is None                   # no calibration -> no km/h


def test_calibrated_speed_matches_known_scale():
    fr = np.arange(0, 8)
    xy = np.c_[fr * 10.0, np.zeros(8)]                # 10 px/frame
    cal = Calibration.from_scale((0, 0), (100, 0), 1.0)   # 0.01 m/px
    m = estimate_speed_metrics(fr, xy, 100.0, impact_frame=0, calibration=cal)
    # 10 px/frame * 100 fps = 1000 px/s = 10 m/s = 36 km/h
    assert m.post_speed_ms == pytest.approx(10.0, rel=1e-6)
    assert m.post_speed_kmh == pytest.approx(36.0, rel=1e-6)
    assert m.post_speed_px_s == pytest.approx(1000.0, rel=1e-6)


def test_insufficient_points_gives_no_speed():
    m = estimate_speed_metrics([5, 6], np.array([[0, 0], [10, 10.0]]), 60.0, 5)
    assert not m.reliable and m.post_impact_speed is None and m.reasons


def test_no_reliable_window_after_impact_reports_reason():
    fr, xy, _ = _synthetic_track(n=12)
    m = estimate_speed_metrics(fr, xy, 120.0, impact_frame=200)   # impact after all data
    assert m.post_impact_speed is None and not m.reliable
