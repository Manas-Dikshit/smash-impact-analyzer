"""Approximate racket-shuttle impact detection from several indicators.

Indicators (all computed from measured points, never from invented data):
  * trajectory: change of direction and speed between a line fit *before* and *after*
    each candidate frame (the strongest cue when the contact is visible)
  * proximity: distance of the nearest wrist to the shuttle (pose, optional)
  * wrist motion: wrist speed peak near the candidate frame (pose, optional)
If the shuttle is only seen *after* the hit, the contact itself is not observed; the
result is then flagged as an estimate with low confidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .physics_engine import fit_window_velocity


@dataclass
class ImpactResult:
    frame: Optional[int]
    time_s: Optional[float]
    confidence: float
    method: str                      # "auto" | "auto-estimate" | "manual" | "none"
    components: Dict[str, float] = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _unit_angle_deg(v1, v2) -> float:
    n1, n2 = np.hypot(*v1), np.hypot(*v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    c = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
    return float(np.degrees(np.arccos(c)))


def trajectory_scores(frames: np.ndarray, xy: np.ndarray, fps: float,
                      side_frames: int) -> pd.DataFrame:
    """For each measured frame k: direction change, speed ratio and combined score (0..1)."""
    rows = []
    for k, f in enumerate(frames):
        pre = (frames >= f - side_frames) & (frames <= f)
        post = (frames >= f) & (frames <= f + side_frames)
        if pre.sum() < 2 or post.sum() < 2:
            continue
        a = fit_window_velocity(frames[pre], xy[pre], fps)
        b = fit_window_velocity(frames[post], xy[post], fps)
        if a is None or b is None:
            continue
        ang = _unit_angle_deg((a.vx, a.vy), (b.vx, b.vy))
        change = abs(b.speed - a.speed) / max(a.speed, b.speed, 1e-9)
        score = 0.5 * min(ang / 60.0, 1.0) + 0.5 * min(change / 0.6, 1.0)
        rows.append(dict(frame=int(f), angle_deg=ang, speed_change=change,
                         speed_ratio=b.speed / max(a.speed, 1e-9), traj_score=score))
    return pd.DataFrame(rows, columns=["frame", "angle_deg", "speed_change", "speed_ratio",
                                       "traj_score"])


def detect_impact(track_df: pd.DataFrame, fps: float, pose_df: Optional[pd.DataFrame] = None,
                  manual_frame: Optional[int] = None, min_confidence: float = 0.30) -> ImpactResult:
    if manual_frame is not None:
        return ImpactResult(int(manual_frame), float(manual_frame / fps), 1.0, "manual",
                            note="Impact frame selected by the user.")
    m = track_df[track_df["status"].isin(["detected", "manual"])]
    if len(m) < 4:
        return ImpactResult(None, None, 0.0, "none",
                            note="Fewer than 4 shuttle points tracked - impact cannot be detected. "
                                 "Mark the shuttle manually or select the impact frame.")
    frames = m["frame"].to_numpy(int)
    xy = m[["x_raw", "y_raw"]].to_numpy(float)
    side = max(3, int(round(0.08 * fps)))
    ts = trajectory_scores(frames, xy, fps, side)

    prox = wspeed = None
    if pose_df is not None and len(pose_df):
        prox, wspeed = _pose_cues(m, pose_df)

    best, best_total = None, -1.0
    if len(ts):
        for _, r in ts.iterrows():
            f = int(r.frame)
            comps = {"trajectory": float(r.traj_score)}
            w = {"trajectory": 0.6}
            if prox is not None and f in prox:
                comps["proximity"] = prox[f]; w["proximity"] = 0.25
            if wspeed is not None and f in wspeed:
                comps["wrist_motion"] = wspeed[f]; w["wrist_motion"] = 0.15
            total = sum(comps[k] * w[k] for k in comps) / sum(w.values())
            # an impact needs a clear trajectory event; proximity alone must not win
            if r.traj_score >= 0.15 and total > best_total:
                best, best_total = (f, comps, r), total
    if best is not None and best_total >= min_confidence:
        f, comps, r = best
        return ImpactResult(f, f / fps, float(min(best_total, 1.0)), "auto", comps,
                            note=f"Direction change {r.angle_deg:.0f}°, speed ratio "
                                 f"{r.speed_ratio:.2f} across frame {f}.")
    # Fallback: shuttle only visible after contact, or no clear event.
    f0 = int(frames[0])
    if prox:
        f0 = max(prox, key=prox.get)
        note = "No clear trajectory event; estimated from wrist-shuttle proximity."
    else:
        note = ("No clear trajectory event. The contact is probably not visible; the first "
                "tracked frame is used as an upper bound. Select the impact frame manually "
                "for a better result.")
    return ImpactResult(f0, f0 / fps, 0.15, "auto-estimate", {}, note)


def _pose_cues(m: pd.DataFrame, pose_df: pd.DataFrame):
    need = {"frame", "l_wrist_x", "l_wrist_y", "r_wrist_x", "r_wrist_y", "shoulder_width_px"}
    if not need.issubset(pose_df.columns):
        return None, None
    p = pose_df.set_index("frame")
    prox, wsp = {}, {}
    wmax = np.nanmax(np.r_[p.get("l_wrist_speed", pd.Series([np.nan])).to_numpy(float),
                           p.get("r_wrist_speed", pd.Series([np.nan])).to_numpy(float), 1e-9])
    for f, x, y in zip(m["frame"], m["x_raw"], m["y_raw"]):
        f = int(f)
        if f not in p.index:
            continue
        r = p.loc[f]
        sw = r["shoulder_width_px"]
        ds = [np.hypot(r[a] - x, r[b] - y) for a, b in (("l_wrist_x", "l_wrist_y"),
                                                       ("r_wrist_x", "r_wrist_y"))
              if np.isfinite(r[a]) and np.isfinite(r[b])]
        if ds and np.isfinite(sw) and sw > 0:
            prox[f] = float(np.exp(-min(ds) / (2.5 * sw)))   # ~1 when the wrist is at the shuttle
        sp = [r.get(c, np.nan) for c in ("l_wrist_speed", "r_wrist_speed")]
        sp = [s for s in sp if np.isfinite(s)]
        if sp and wmax > 0:
            wsp[f] = float(max(sp) / wmax)
    return (prox or None), (wsp or None)
