"""End-to-end analysis orchestration (keeps app.py thin)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import performance_analyzer as perf
from .court_calibration import Calibration
from .impact_detector import ImpactResult, detect_impact
from .physics_engine import (SpeedMetrics, default_window_frames, estimate_speed_metrics,
                             fit_window_velocity, speed_timeseries)
from .pose_analyzer import (ModelMissingError, PoseAnalyzer, PoseDetection, pose_features,
                            summarize_pose)
from .shuttle_detector import Candidate, DetectorParams, ShuttleDetector
from .shuttle_tracker import (TrackerParams, auto_track, detection_ratio, finalize_track,
                              measured_points, tracking_confidence)
from .video_processor import VideoInfo, iter_frames, open_video_info

Progress = Optional[Callable[[float, str], None]]


@dataclass
class AnalysisParams:
    start_frame: int = 0
    end_frame: Optional[int] = None
    fps_override: Optional[float] = None
    sensitivity: str = "Medium"
    roi: Optional[Tuple[int, int, int, int]] = None
    use_pose: bool = True
    pose_stride: int = 1
    player_height_m: Optional[float] = None
    window_frames: Optional[int] = None
    detector_params: Optional[DetectorParams] = None
    tracker_params: Optional[TrackerParams] = None


@dataclass
class AnalysisResult:
    info: VideoInfo
    params: AnalysisParams
    frames: List[int]
    candidates: Dict[int, List[Candidate]]
    auto_points: List[Tuple[int, float, float, float]]
    poses: Dict[int, Optional[PoseDetection]]
    pose_df: Optional[pd.DataFrame]
    track_df: pd.DataFrame
    impact: ImpactResult
    speed: SpeedMetrics
    speed_ts: pd.DataFrame
    pose_summary: dict
    performance: dict
    calibration: Calibration
    manual_points: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    rejected: List[int] = field(default_factory=list)
    manual_impact: Optional[int] = None
    use_auto: bool = True
    warnings: List[str] = field(default_factory=list)
    tracking_conf: float = 0.0
    detection_ratio: float = 0.0
    name: str = "Attempt"


def run_analysis(video_path: str, params: AnalysisParams, calibration: Optional[Calibration] = None,
                 pose_analyzer: Optional[PoseAnalyzer] = None, progress: Progress = None
                 ) -> AnalysisResult:
    cb = progress or (lambda f, m: None)
    info = open_video_info(video_path, params.fps_override)
    start = max(0, params.start_frame)
    end = min(info.frame_count - 1, params.end_frame if params.end_frame is not None
              else info.frame_count - 1)
    if end - start < 4:
        raise ValueError("The selected segment is too short (need at least 5 frames).")
    warnings = list(info.warnings)
    n = end - start + 1

    cb(0.02, "Decoding video once for shuttle and pose…")
    detector = (params.detector_params or
                DetectorParams.from_sensitivity(params.sensitivity, roi=params.roi))
    det = ShuttleDetector((info.width, info.height), detector)
    frames = list(range(start, end + 1))
    poses: Dict[int, Optional[PoseDetection]] = {}
    pose_df = None
    do_pose = params.use_pose and pose_analyzer is not None
    stride = max(1, params.pose_stride)
    prev = None

    def frames_with_pose():
        nonlocal prev
        for idx, frame in iter_frames(video_path, start, end):
            if do_pose and (idx - start) % stride == 0:
                d = pose_analyzer.detect(frame, prev)
                poses[idx] = d
                if d is not None:
                    prev = ((d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2)
            yield idx, frame

    cands = det.detect_sequence(frames_with_pose(),
                                progress=lambda k: cb(0.02 + 0.8 * k / n, "Analysing frames…"))

    if do_pose:
        pose_df = pose_features(poses, sorted(poses), info.fps)
        pose_rate = float(pose_df["pose_detected"].mean())
        if stride > 1:          # fill skipped frames by linear interpolation of numeric columns
            full = pd.DataFrame({"frame": frames}).merge(pose_df, on="frame", how="left")
            num = full.columns.difference(["frame", "pose_detected"])
            full[num] = full[num].interpolate(limit_area="inside")
            full["pose_detected"] = full["pose_detected"].eq(True)
            full["time_s"] = full["frame"] / info.fps
            pose_df = full
        if pose_rate < 0.3:
            warnings.append("Player pose detected in fewer than 30 % of frames.")
    elif params.use_pose:
        warnings.append("Pose analysis skipped: pose model not available. Run `python download.py`.")

    cb(0.88, "Tracking shuttlecock…")
    tp = (replace(params.tracker_params, frame_width=info.width) if params.tracker_params
          else TrackerParams(frame_width=info.width))
    auto_pts = auto_track(cands, tp)
    res = AnalysisResult(info, params, frames, cands, auto_pts, poses, pose_df,
                         pd.DataFrame(), ImpactResult(None, None, 0, "none"), SpeedMetrics(),
                         pd.DataFrame(), {}, {}, calibration or Calibration.none(),
                         warnings=warnings)
    recompute(res)
    cb(1.0, "Done")
    return res


UNSET = object()


def recompute(res: AnalysisResult, manual_points: Optional[dict] = None,
              rejected: Optional[list] = None, manual_impact=UNSET,
              use_auto: Optional[bool] = None, calibration: Optional[Calibration] = None
              ) -> AnalysisResult:
    """Re-run tracking finalisation, impact, physics and scoring (no video decoding)."""
    if manual_points is not None: res.manual_points = dict(manual_points)
    if rejected is not None: res.rejected = list(rejected)
    if manual_impact is not UNSET:          # None clears a manual impact selection
        res.manual_impact = manual_impact
    if use_auto is not None: res.use_auto = use_auto
    if calibration is not None: res.calibration = calibration
    info, p = res.info, res.params
    tp = (replace(p.tracker_params, frame_width=info.width) if p.tracker_params
          else TrackerParams(frame_width=info.width))

    res.track_df = finalize_track(res.frames, info.fps, res.auto_points, tp, res.manual_points,
                                  res.rejected, res.use_auto)
    res.tracking_conf = tracking_confidence(res.track_df)
    res.detection_ratio = detection_ratio(res.track_df)
    res.impact = detect_impact(res.track_df, info.fps, res.pose_df, res.manual_impact)

    fr, xy = measured_points(res.track_df)
    res.speed = estimate_speed_metrics(fr, xy, info.fps, res.impact.frame, res.calibration,
                                       p.window_frames)
    res.speed_ts = speed_timeseries(fr, xy, info.fps, res.calibration, p.window_frames)
    res.pose_summary = (summarize_pose(res.pose_df, res.impact.frame, info.fps, p.player_height_m)
                        if res.pose_df is not None else {"available": False,
                                                          "reason": "Pose not computed."})
    post_v = None
    if res.impact.frame is not None and len(fr) >= 2:
        sel = (fr >= res.impact.frame) & (fr <= res.impact.frame + default_window_frames(info.fps))
        if sel.sum() >= 2:
            f = fit_window_velocity(fr[sel], xy[sel], info.fps)
            post_v = (f.vx, f.vy) if f else None
    res.performance = perf.compute_index(res.speed, res.tracking_conf, res.pose_summary, post_v)

    w = [x for x in res.warnings if not x.startswith("[auto]")]
    if res.tracking_conf < 0.4 and len(fr) > 0:
        w.append("[auto] Low tracking confidence - consider manual correction.")
    if len(fr) < 4:
        w.append("[auto] Shuttlecock barely tracked: try higher sensitivity, an ROI, or mark "
                 "the shuttle manually.")
    if res.impact.method in ("auto-estimate", "none"):
        w.append("[auto] Impact frame is uncertain - select it manually if the contact is visible.")
    res.warnings = w
    return res
