import numpy as np
import pandas as pd
import pytest

from src.court_calibration import Calibration, CalibrationError
from src.impact_detector import detect_impact
from src.pipeline import AnalysisParams, recompute, run_analysis
from src.shuttle_detector import DetectorParams, ShuttleDetector
from src.shuttle_tracker import (TrackerParams, auto_track, finalize_track, measured_points,
                                 rts_smooth)
from src.video_processor import iter_frames, open_video_info
from tests.synthetic import shuttle_positions, write_video

IMPACT, FPS = 40, 60


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("clip") / "smash.avi"
    truth = write_video(p, n_frames=90, impact=IMPACT, fps=FPS)
    return str(p), truth


def test_smoother_reduces_noise():
    rng = np.random.default_rng(1)
    frames = list(range(60))
    true = {f: (100 + 7 * f, 50 + 3 * f) for f in frames}
    meas = {f: (x + rng.normal(0, 3), y + rng.normal(0, 3), 3.0) for f, (x, y) in true.items()}
    sm = rts_smooth(frames, meas, accel_sigma=0.5, vel_sigma0=10)
    raw_err = np.mean([np.hypot(meas[f][0] - true[f][0], meas[f][1] - true[f][1]) for f in frames])
    sm_err = np.mean([np.hypot(sm[f][0] - true[f][0], sm[f][1] - true[f][1]) for f in frames])
    assert sm_err < 0.7 * raw_err


def test_detector_and_tracker_follow_the_shuttle(clip):
    path, truth = clip
    info = open_video_info(path)
    cands = ShuttleDetector((info.width, info.height), DetectorParams()).detect_sequence(iter_frames(path))
    pts = auto_track(cands, TrackerParams(frame_width=info.width))
    assert len(pts) >= 50
    err = [np.hypot(x - truth[f][0], y - truth[f][1]) for f, x, y, _ in pts]
    assert np.mean(err) < 2.0 and np.max(err) < 8.0
    # the track must bridge the impact (direction/speed change)
    frames = [p[0] for p in pts]
    assert min(frames) < IMPACT - 5 and max(frames) > IMPACT + 5


def test_impact_frame_selection_automatic(clip):
    path, _ = clip
    res = run_analysis(path, AnalysisParams(use_pose=False))
    assert res.impact.method == "auto"
    assert abs(res.impact.frame - IMPACT) <= 1
    assert res.impact.confidence > 0.3


def test_impact_manual_override_and_flags(clip):
    path, _ = clip
    res = run_analysis(path, AnalysisParams(use_pose=False))
    recompute(res, manual_impact=45)
    assert res.impact.method == "manual" and res.impact.frame == 45 and res.impact.confidence == 1.0
    recompute(res, manual_impact=None)                 # clearing returns to automatic
    assert res.impact.method == "auto"


def test_manual_points_are_distinguished_from_auto(clip):
    path, truth = clip
    res = run_analysis(path, AnalysisParams(use_pose=False))
    recompute(res, manual_points={20: (truth[20][0] + 3, truth[20][1])})
    row = res.track_df[res.track_df.frame == 20].iloc[0]
    assert row.status == "manual" and row.source == "manual" and row.confidence == 1.0
    assert (res.track_df.status == "detected").sum() > 30
    recompute(res, rejected=[21])
    assert res.track_df[res.track_df.frame == 21].iloc[0].status == "interpolated"


def test_tracking_loss_does_not_crash(tmp_path):
    p = tmp_path / "invisible.avi"
    write_video(p, n_frames=30, impact=10, shuttle_visible=lambda f: False)
    res = run_analysis(str(p), AnalysisParams(use_pose=False))
    assert res.impact.method in ("none", "auto-estimate")
    assert res.speed.post_impact_speed is None and not res.speed.reliable
    assert res.performance["status"] == "incomplete" and res.performance["index"] is None
    assert res.warnings


def test_speed_in_pixels_and_calibrated_units(clip):
    path, truth = clip
    cal = Calibration.from_scale((0, 0), (200, 0), 2.0)         # 0.01 m/px
    res = run_analysis(path, AnalysisParams(use_pose=False), cal)
    v_true = np.hypot(38, 20) * FPS                              # px/s right after the hit
    assert 0.7 * v_true < res.speed.post_speed_px_s <= 1.02 * v_true
    assert res.speed.post_speed_ms == pytest.approx(res.speed.post_speed_px_s * 0.01, rel=1e-6)
    assert res.speed.post_speed_kmh == pytest.approx(res.speed.post_speed_ms * 3.6, rel=1e-6)
    res2 = run_analysis(path, AnalysisParams(use_pose=False))   # uncalibrated
    assert res2.speed.post_speed_ms is None and res2.speed.post_speed_px_s > 0


def test_calibration_scale_and_homography():
    c = Calibration.from_scale((0, 0), (300, 400), 5.0)          # 500 px = 5 m
    assert c.meters_per_pixel == pytest.approx(0.01)
    img = [(100, 500), (700, 500), (600, 100), (200, 100)]
    h = Calibration.from_court_corners(img, 6.1, 13.4)
    w = h.to_world(np.array(img, float))
    assert np.allclose(w, [(0, 0), (6.1, 0), (6.1, 13.4), (0, 13.4)], atol=1e-4)
    assert h.reprojection_error_m() < 1e-4
    assert np.isnan(h.to_world(np.array([[np.nan, 1.0]]))).all()
    with pytest.raises(CalibrationError):
        Calibration.from_scale((0, 0), (1, 1), 1.0)
    with pytest.raises(CalibrationError):
        Calibration.from_homography([(0, 0), (1, 1), (2, 2), (3, 3)], [(0, 0), (1, 0), (1, 1), (0, 1)])


def test_custom_tuning_params_are_honoured(clip):
    path, _ = clip
    params = AnalysisParams(use_pose=False,
                            detector_params=DetectorParams(min_area=10_000),
                            tracker_params=TrackerParams(max_gap=0))
    res = run_analysis(path, params)
    assert res.auto_points == []
    assert res.params.tracker_params.max_gap == 0
