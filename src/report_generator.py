"""CSV / JSON report built only from computed analysis data."""
from __future__ import annotations

import json
import platform
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

LIMITATIONS = [
    "Single-camera video gives 2-D image-plane motion; true 3-D shuttle speed is not measured.",
    "m/s and km/h appear only when a calibration was supplied and are approximate "
    "(a flying shuttle is not on the calibration plane).",
    "Shuttle speed drops quickly after impact (drag); low frame rates can miss the initial speed.",
    "Impact detection is an estimate from trajectory/pose cues, not a contact sensor.",
    "Pose angles are 2-D projections - shoulder rotation / wrist biomechanics are not measured.",
    "The Smash Performance Index is experimental and not a validated athletic standard.",
    "Not equivalent to a radar measurement; no validation against radar data is included.",
]


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def frame_table(res) -> pd.DataFrame:
    """Per-frame data: timestamps, coordinates, status, confidence, velocity estimates."""
    t = res.track_df.copy()
    t = t.rename(columns={"x": "x_smooth_px", "y": "y_smooth_px", "x_raw": "x_px", "y_raw": "y_px"})
    cal = res.calibration
    if cal.is_calibrated:
        w = cal.to_world(t[["x_px", "y_px"]].to_numpy(float))
        t["x_court_m"], t["y_court_m"] = w[:, 0], w[:, 1]
    ts = res.speed_ts
    unit = "m_s" if cal.is_calibrated else "px_s"
    for kind, col in (("pair", f"speed_pair_{unit}"), ("window", f"speed_window_{unit}")):
        if len(ts) and (ts.kind == kind).any():
            s = ts[ts.kind == kind].groupby("frame")["speed"].mean().rename(col)
            t = t.merge(s, left_on="frame", right_index=True, how="left")
        else:
            t[col] = np.nan
    t["is_impact_frame"] = t["frame"] == res.impact.frame
    return t


def build_report(res) -> dict:
    sp, im = res.speed, res.impact
    return _clean(dict(
        generated_at=datetime.now().isoformat(timespec="seconds"),
        software=dict(name="Smash Impact Analyzer", python=platform.python_version()),
        video=res.info.to_dict(),
        segment=dict(start_frame=res.frames[0], end_frame=res.frames[-1],
                     start_s=res.frames[0] / res.info.fps, end_s=res.frames[-1] / res.info.fps),
        calibration=res.calibration.describe(),
        impact=im.to_dict(),
        speed=sp.to_dict(),
        tracking=dict(confidence=res.tracking_conf, detection_ratio=res.detection_ratio,
                      n_manual_points=len(res.manual_points), n_rejected=len(res.rejected),
                      measured_points=int(res.track_df.status.isin(["detected", "manual"]).sum())),
        pose=res.pose_summary,
        performance=res.performance,
        warnings=res.warnings,
        limitations=LIMITATIONS,
    ))


def to_json_bytes(res) -> bytes:
    rep = build_report(res)
    rep["frames"] = _clean(frame_table(res).to_dict(orient="records"))
    return json.dumps(rep, indent=2).encode("utf-8")


def to_csv_bytes(res) -> bytes:
    return frame_table(res).to_csv(index=False).encode("utf-8")


def save_report(res, out_dir, stem: str = "analysis") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    try:
        (out / f"{stem}.json").write_bytes(to_json_bytes(res)); paths["json"] = str(out / f"{stem}.json")
        (out / f"{stem}.csv").write_bytes(to_csv_bytes(res)); paths["csv"] = str(out / f"{stem}.csv")
    except OSError as exc:
        raise RuntimeError(f"Failed to export the report: {exc}") from exc
    return paths


def save_static_plots(res, out_dir, stem: str = "analysis") -> Optional[str]:
    """Optional Matplotlib PNG (trajectory + speed) for slides/papers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = res.track_df; m = t[t.status.isin(["detected", "manual"])]
    ax[0].plot(t.x, t.y, color="gray", lw=1); ax[0].scatter(m.x_raw, m.y_raw, s=12, c="teal")
    ax[0].invert_yaxis(); ax[0].set_aspect("equal"); ax[0].set_title("Trajectory (px)")
    w = res.speed_ts[res.speed_ts.kind == "window"] if len(res.speed_ts) else res.speed_ts
    if len(w):
        ax[1].plot(w.t, w.speed, "-o", color="teal")
    if res.impact.time_s is not None:
        ax[1].axvline(res.impact.time_s, color="red", ls="--")
    ax[1].set_title(f"Speed ({'m/s' if res.speed.calibrated else 'px/s'})"); ax[1].set_xlabel("t (s)")
    p = out / f"{stem}.png"; fig.tight_layout(); fig.savefig(p, dpi=140); plt.close(fig)
    return str(p)
