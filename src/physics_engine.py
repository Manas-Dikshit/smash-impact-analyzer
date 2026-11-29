"""Physics: pixel/metric velocity, windowed speed estimation, unit conversion.

Design rules (see README "Scientific limitations"):
* Speeds come from *least-squares line fits over several frames*, not from a single
  noisy frame pair. A window is only "reliable" if it contains enough measured
  points and the points are collinear within a tolerance.
* Physical units (m/s, km/h) are produced only when a calibration is supplied.
* Drag is not modelled: speed is reported for the earliest reliable window after
  impact, and acceleration is just the observed trend of speed vs time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

MS_TO_KMH = 3.6


# ---------------------------------------------------------------- basics
def ms_to_kmh(v_ms: Optional[float]) -> Optional[float]:
    return None if v_ms is None else v_ms * MS_TO_KMH


def kmh_to_ms(v_kmh: Optional[float]) -> Optional[float]:
    return None if v_kmh is None else v_kmh / MS_TO_KMH


def frame_dt(frame1: int, frame2: int, fps: float) -> float:
    """Δt = (frame2 - frame1) / FPS"""
    if fps <= 0:
        raise ValueError("fps must be positive")
    return (frame2 - frame1) / fps


def pixel_distance(p1: Sequence[float], p2: Sequence[float]) -> float:
    """d = sqrt((x2-x1)^2 + (y2-y1)^2)"""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def pixel_velocity(p1: Sequence[float], p2: Sequence[float], frame1: int, frame2: int,
                   fps: float) -> float:
    """v = d / Δt   (pixels per second)"""
    dt = frame_dt(frame1, frame2, fps)
    if dt == 0:
        raise ZeroDivisionError("frames are identical")
    return pixel_distance(p1, p2) / dt


# ------------------------------------------------------------ window fits
@dataclass
class WindowFit:
    vx: float
    vy: float
    speed: float          # |v| in coordinate-units per second
    rms: float            # RMS perpendicular-to-line residual, coordinate units
    n_points: int
    t_start: float
    t_end: float
    t_center: float
    path_length: float


def fit_window_velocity(frames: Sequence[int], xy: np.ndarray, fps: float) -> Optional[WindowFit]:
    """Least-squares constant-velocity fit x(t)=x0+vx t, y(t)=y0+vy t."""
    frames = np.asarray(frames, dtype=float)
    xy = np.asarray(xy, dtype=float)
    if len(frames) < 2 or np.ptp(frames) == 0:
        return None
    t = frames / fps
    tc = t - t.mean()
    denom = float(np.sum(tc ** 2))
    vx = float(np.sum(tc * (xy[:, 0] - xy[:, 0].mean())) / denom)
    vy = float(np.sum(tc * (xy[:, 1] - xy[:, 1].mean())) / denom)
    fit_x = xy[:, 0].mean() + vx * tc
    fit_y = xy[:, 1].mean() + vy * tc
    rms = float(np.sqrt(np.mean((xy[:, 0] - fit_x) ** 2 + (xy[:, 1] - fit_y) ** 2)))
    steps = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    return WindowFit(vx, vy, math.hypot(vx, vy), rms, len(frames), float(t[0]), float(t[-1]),
                     float(t.mean()), float(steps.sum()))


def is_window_reliable(fit: Optional[WindowFit], min_points: int = 3,
                       abs_tol: float = 2.0, rel_tol: float = 0.06) -> bool:
    """Enough points and collinear within max(abs_tol, rel_tol * path length)."""
    if fit is None or fit.n_points < min_points:
        return False
    return fit.rms <= max(abs_tol, rel_tol * fit.path_length)


def pair_speed_series(frames: Sequence[int], xy: np.ndarray, fps: float) -> pd.DataFrame:
    """Speed between consecutive *measured* points (noisy; for display/QA only)."""
    frames = np.asarray(frames)
    rows = []
    for i in range(1, len(frames)):
        dt = frame_dt(frames[i - 1], frames[i], fps)
        d = pixel_distance(xy[i - 1], xy[i])
        rows.append(dict(frame=int(frames[i]), time_s=frames[i] / fps,
                         t_mid=0.5 * (frames[i - 1] + frames[i]) / fps,
                         speed=d / dt, gap_frames=int(frames[i] - frames[i - 1])))
    return pd.DataFrame(rows, columns=["frame", "time_s", "t_mid", "speed", "gap_frames"])


def sliding_window_fits(frames: np.ndarray, xy: np.ndarray, fps: float,
                        window_frames: int, min_points: int = 3) -> List[WindowFit]:
    """For every measured point i, fit all measured points within [f_i, f_i + window_frames - 1]."""
    out: List[WindowFit] = []
    frames = np.asarray(frames)
    for i in range(len(frames)):
        sel = (frames >= frames[i]) & (frames <= frames[i] + window_frames - 1)
        if sel.sum() < min_points:
            continue
        fit = fit_window_velocity(frames[sel], xy[sel], fps)
        if fit is not None:
            out.append(fit)
    return out


# ------------------------------------------------------------ main metrics
@dataclass
class SpeedMetrics:
    unit: str = "px/s"                       # coordinate unit of speed_* fields: px/s or m/s
    calibrated: bool = False
    reliable: bool = False
    post_impact_speed: Optional[float] = None   # in `unit`
    pre_impact_speed: Optional[float] = None
    max_speed: Optional[float] = None
    avg_speed: Optional[float] = None
    acceleration: Optional[float] = None        # unit/s^2, trend of window speed after impact
    post_speed_px_s: Optional[float] = None
    post_speed_ms: Optional[float] = None
    post_speed_kmh: Optional[float] = None
    max_speed_ms: Optional[float] = None
    max_speed_kmh: Optional[float] = None
    post_window: Optional[dict] = None
    n_measured: int = 0
    window_frames: int = 0
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def default_window_frames(fps: float) -> int:
    """~40 ms of video, but never fewer than 4 frames (so 3+ points can exist)."""
    return int(max(4, round(0.04 * fps)))


def estimate_speed_metrics(frames: Sequence[int], xy_px: np.ndarray, fps: float,
                           impact_frame: Optional[int], calibration=None,
                           window_frames: Optional[int] = None, min_points: int = 3,
                           post_search_s: float = 0.25) -> SpeedMetrics:
    """Compute pre/post impact, max and average speeds from measured points.

    frames, xy_px : measured (detected or manual) points only, sorted by frame.
    """
    m = SpeedMetrics()
    frames = np.asarray(frames, dtype=int)
    xy_px = np.asarray(xy_px, dtype=float)
    m.n_measured = int(len(frames))
    m.window_frames = window_frames or default_window_frames(fps)
    use_world = calibration is not None and getattr(calibration, "is_calibrated", False)
    m.calibrated = bool(use_world)
    m.unit = "m/s" if use_world else "px/s"
    if len(frames) < min_points:
        m.reasons.append(f"Only {len(frames)} shuttlecock point(s) measured; need at least "
                         f"{min_points} to fit a velocity.")
        return m
    xy = calibration.to_world(xy_px) if use_world else xy_px

    fits = sliding_window_fits(frames, xy, fps, m.window_frames, min_points)
    # also fit in pixel space (always) so px/s is available even when calibrated
    fits_px = sliding_window_fits(frames, xy_px, fps, m.window_frames, min_points) if use_world else fits
    tol_abs = 0.02 if use_world else 2.0   # collinearity tolerance (m or px)
    reliable = [(f, fp) for f, fp in zip(fits, fits_px) if is_window_reliable(f, min_points, tol_abs)]
    if not reliable:
        m.reasons.append("No window of consecutive frames had enough collinear points. "
                         "Tracking is too sparse or noisy for a reliable speed.")
        return m

    speeds = np.array([f.speed for f, _ in reliable])
    m.max_speed = float(speeds.max())
    path = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])).sum()
    span = (frames[-1] - frames[0]) / fps
    m.avg_speed = float(path / span) if span > 0 else None

    # Post-impact: earliest windows starting at/after impact (first 0.25 s by default)
    if impact_frame is not None:
        lim = impact_frame + max(m.window_frames, int(round(post_search_s * fps)))
        post = [(f, fp) for f, fp in reliable
                if impact_frame <= round(f.t_start * fps) <= lim]
        pre = [(f, fp) for f, fp in reliable if round(f.t_end * fps) <= impact_frame]
        if post:
            # maximum reliable multi-frame estimate (never a single-frame value)
            best, best_px = max(post, key=lambda p: p[0].speed)
            m.post_impact_speed = best.speed
            m.post_speed_px_s = best_px.speed
            m.post_window = dict(t_start=best.t_start, t_end=best.t_end, n_points=best.n_points,
                                 rms=best.rms)
            if len(post) >= 3:
                tc = np.array([f.t_center for f, _ in post])
                sp = np.array([f.speed for f, _ in post])
                if np.ptp(tc) > 0:
                    m.acceleration = float(np.polyfit(tc, sp, 1)[0])
            if post[0][0].t_start * fps > impact_frame + 2 * m.window_frames:
                m.reasons.append("Earliest reliable window starts well after the impact; the "
                                 "true initial speed was probably missed (drag slows the "
                                 "shuttle quickly).")
        else:
            m.reasons.append("No reliable window after the impact frame: initial post-impact "
                             "speed could not be estimated.")
        if pre:
            m.pre_impact_speed = pre[-1][0].speed
    else:
        m.reasons.append("No impact frame; post-impact speed unavailable.")

    m.reliable = m.post_impact_speed is not None
    if use_world:
        m.post_speed_ms = m.post_impact_speed
        m.post_speed_kmh = ms_to_kmh(m.post_speed_ms)
        m.max_speed_ms = m.max_speed
        m.max_speed_kmh = ms_to_kmh(m.max_speed)
    else:
        m.post_speed_px_s = m.post_impact_speed
        m.reasons.append("No calibration: speed is in pixels/second only. m/s and km/h are not "
                         "shown because they cannot be trusted without a calibration.")
    return m


def speed_timeseries(frames: np.ndarray, xy_px: np.ndarray, fps: float, calibration=None,
                     window_frames: Optional[int] = None, min_points: int = 3) -> pd.DataFrame:
    """Per-window and per-pair speed estimates for plotting / export."""
    frames = np.asarray(frames, dtype=int)
    wf = window_frames or default_window_frames(fps)
    use_world = calibration is not None and getattr(calibration, "is_calibrated", False)
    xy = calibration.to_world(xy_px) if use_world else np.asarray(xy_px, float)
    rows = []
    if len(frames) >= 2:
        for _, r in pair_speed_series(frames, xy, fps).iterrows():
            rows.append(dict(kind="pair", frame=int(r.frame), t=r.t_mid, speed=r.speed))
    for f in sliding_window_fits(frames, xy, fps, wf, min_points):
        rows.append(dict(kind="window", frame=int(round(f.t_center * fps)), t=f.t_center,
                         speed=f.speed, reliable=is_window_reliable(
                             f, min_points, 0.02 if use_world else 2.0), rms=f.rms,
                         n_points=f.n_points))
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["kind", "frame", "t", "speed", "reliable", "rms", "n_points"])
    df["unit"] = "m/s" if use_world else "px/s"
    return df
