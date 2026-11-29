"""Frame overlays (OpenCV) and interactive charts (Plotly)."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .pose_analyzer import KP, SKELETON, PoseDetection
from .video_processor import iter_frames

# BGR colours for OpenCV overlays
C_AUTO, C_MANUAL, C_INTERP = (120, 220, 60), (0, 140, 255), (160, 160, 160)
C_IMPACT, C_SKEL, C_JOINT = (60, 60, 255), (255, 200, 80), (255, 255, 255)
PLOT_TEMPLATE = "plotly_dark"
ACCENT, ACCENT2, WARN = "#2dd4bf", "#f59e0b", "#f87171"


# ------------------------------------------------------------ OpenCV overlays
def draw_skeleton(img: np.ndarray, pose: Optional[PoseDetection], min_conf: float = 0.3) -> None:
    if pose is None:
        return
    k, c = pose.kpts, pose.conf
    for a, b in SKELETON:
        if c[a] >= min_conf and c[b] >= min_conf:
            cv2.line(img, tuple(map(int, k[a])), tuple(map(int, k[b])), C_SKEL, 2, cv2.LINE_AA)
    for i in KP.values():
        if c[i] >= min_conf:
            cv2.circle(img, tuple(map(int, k[i])), 4, C_JOINT, -1, cv2.LINE_AA)
            cv2.circle(img, tuple(map(int, k[i])), 4, (0, 0, 0), 1, cv2.LINE_AA)


def draw_trajectory(img: np.ndarray, track: pd.DataFrame, upto: int, impact_frame: Optional[int]):
    t = track[(track.frame <= upto) & track["x"].notna()]
    pts = t[["x", "y"]].to_numpy()
    st = t["status"].to_numpy()
    for i in range(1, len(pts)):
        col = C_MANUAL if st[i] == "manual" else (C_INTERP if st[i] == "interpolated" else C_AUTO)
        cv2.line(img, tuple(np.round(pts[i - 1]).astype(int)), tuple(np.round(pts[i]).astype(int)),
                 col, 2, cv2.LINE_AA)
    for (x, y), s in zip(pts, st):
        if s == "manual":
            cv2.rectangle(img, (int(x) - 4, int(y) - 4), (int(x) + 4, int(y) + 4), C_MANUAL, -1)
        elif s == "detected":
            cv2.circle(img, (int(x), int(y)), 3, C_AUTO, -1, cv2.LINE_AA)
    cur = t[t.frame == upto]
    if len(cur):
        x, y = int(cur.x.iloc[0]), int(cur.y.iloc[0])
        cv2.circle(img, (x, y), 11, C_AUTO if cur.status.iloc[0] == "detected" else C_MANUAL, 2, cv2.LINE_AA)
    if impact_frame is not None:
        ip = track[track.frame == impact_frame]
        if len(ip) and np.isfinite(ip.x.iloc[0]):
            x, y = int(ip.x.iloc[0]), int(ip.y.iloc[0])
            cv2.drawMarker(img, (x, y), C_IMPACT, cv2.MARKER_TILTED_CROSS, 26, 2, cv2.LINE_AA)


def _label(img, text, org, scale=0.6, color=(255, 255, 255)):
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 4, y - h - 4), (x + w + 4, y + b), (20, 20, 20), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def annotate_frame(frame: np.ndarray, res, idx: int, show_pose: bool = True,
                   show_traj: bool = True) -> np.ndarray:
    img = frame.copy()
    if show_pose:
        draw_skeleton(img, res.poses.get(idx))
    if show_traj and len(res.track_df):
        draw_trajectory(img, res.track_df, idx, res.impact.frame)
    s = max(0.5, img.shape[1] / 1600)
    _label(img, f"frame {idx}   t = {idx / res.info.fps:.3f} s", (12, int(28 * s * 1.6)), 0.6 * s * 1.6)
    row = res.track_df[res.track_df.frame == idx]
    if len(row):
        st = row.status.iloc[0]
        _label(img, f"shuttle: {st}", (12, int(56 * s * 1.6)), 0.55 * s * 1.6,
               C_MANUAL if st == "manual" else (C_AUTO if st == "detected" else (200, 200, 200)))
    if res.impact.frame is not None and abs(idx - res.impact.frame) <= 2:
        _label(img, f"IMPACT ({res.impact.method})", (12, int(84 * s * 1.6)), 0.6 * s * 1.6, C_IMPACT)
    sp = res.speed
    if res.impact.frame is not None and idx >= res.impact.frame and sp.post_impact_speed is not None:
        txt = (f"post-impact: {sp.post_speed_ms:.1f} m/s ({sp.post_speed_kmh:.0f} km/h)"
               if sp.calibrated else f"post-impact: {sp.post_speed_px_s:.0f} px/s (uncalibrated)")
        _label(img, txt, (12, img.shape[0] - 16), 0.6 * s * 1.6)
    return img


def render_annotated_video(video_path: str, res, out_path: str, max_width: int = 1280,
                           progress: Optional[Callable[[float], None]] = None) -> str:
    """Write an annotated MP4 of the analysed segment (re-encoded to H.264 if ffmpeg is present)."""
    start, end = res.frames[0], res.frames[-1]
    h, w = res.info.height, res.info.width
    sc = min(1.0, max_width / w)
    size = (int(w * sc) // 2 * 2, int(h * sc) // 2 * 2)
    raw = str(Path(out_path).with_suffix(".raw.mp4"))
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), res.info.fps, size)
    if not vw.isOpened():
        raise RuntimeError("Could not open a video writer for the annotated video.")
    n = end - start + 1
    for k, (idx, frame) in enumerate(iter_frames(video_path, start, end)):
        img = annotate_frame(frame, res, idx)
        vw.write(cv2.resize(img, size, interpolation=cv2.INTER_AREA) if sc < 1 else img)
        if progress:
            progress((k + 1) / n)
    vw.release()
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path],
                           capture_output=True, timeout=300)
        if r.returncode == 0:
            Path(raw).unlink(missing_ok=True)
            return out_path
    except Exception:  # noqa: BLE001 - fall back to the mp4v file
        pass
    shutil.move(raw, out_path)
    return out_path


# ------------------------------------------------------------ Plotly figures
def _style(fig, title=None, height=360):
    fig.update_layout(template=PLOT_TEMPLATE, title=title, height=height, margin=dict(l=50, r=20, t=50, b=40),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.12, x=0), font=dict(size=13))
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.08)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
    return fig


def _vline(fig, x, text, color=WARN):
    fig.add_vline(x=x, line=dict(color=color, dash="dash", width=2), annotation_text=text,
                  annotation_position="top")


def speed_figure(res) -> go.Figure:
    ts, sp = res.speed_ts, res.speed
    unit = "m/s" if sp.calibrated else "px/s"
    fig = go.Figure()
    if len(ts):
        pair = ts[ts.kind == "pair"]
        win = ts[ts.kind == "window"]
        fig.add_trace(go.Scatter(x=pair.t, y=pair.speed, mode="markers", name="frame-pair speed (noisy)",
                                 marker=dict(size=6, color="rgba(160,160,160,0.6)")))
        if len(win):
            okw = win[win.reliable == True]  # noqa: E712
            badw = win[win.reliable != True]  # noqa: E712
            fig.add_trace(go.Scatter(x=okw.t, y=okw.speed, mode="lines+markers", name="multi-frame fit (reliable)",
                                     line=dict(color=ACCENT, width=3), marker=dict(size=7)))
            if len(badw):
                fig.add_trace(go.Scatter(x=badw.t, y=badw.speed, mode="markers", name="fit rejected (poor)",
                                         marker=dict(size=7, symbol="x", color=WARN)))
    if res.impact.frame is not None:
        _vline(fig, res.impact.time_s, f"impact ({res.impact.method})")
    if sp.post_impact_speed is not None and sp.post_window:
        fig.add_hline(y=sp.post_impact_speed, line=dict(color=ACCENT2, dash="dot"),
                      annotation_text=f"post-impact {sp.post_impact_speed:.1f} {unit}")
    fig.update_xaxes(title="time (s)"); fig.update_yaxes(title=f"speed ({unit})")
    return _style(fig, "Shuttlecock speed vs time")


def position_figure(res) -> go.Figure:
    t = res.track_df
    fig = go.Figure()
    tr = t[t["x"].notna()]
    for col, name, color in (("x", "x (px)", ACCENT), ("y", "y (px, down)", ACCENT2)):
        fig.add_trace(go.Scatter(x=tr.time_s, y=tr[col], mode="lines", name=f"{name} smoothed",
                                 line=dict(color=color, width=2)))
        for status, sym in (("detected", "circle"), ("manual", "square")):
            s = t[t.status == status]
            fig.add_trace(go.Scatter(x=s.time_s, y=s[f"{col}_raw"], mode="markers",
                                     name=f"{col} {status}", showlegend=False,
                                     marker=dict(size=7 if status == "detected" else 10, symbol=sym,
                                                 color=color, line=dict(width=1, color="white"))))
    if res.impact.frame is not None:
        _vline(fig, res.impact.time_s, "impact")
    fig.update_xaxes(title="time (s)"); fig.update_yaxes(title="position (px)")
    return _style(fig, "Shuttlecock position vs time")


def trajectory_figure(res, bg_bgr: Optional[np.ndarray] = None) -> go.Figure:
    W, H = res.info.width, res.info.height
    fig = go.Figure()
    if bg_bgr is not None:
        s = min(1.0, 960 / W)
        small = cv2.resize(bg_bgr, (int(W * s), int(H * s)))
        fig.add_trace(go.Image(z=cv2.cvtColor(small, cv2.COLOR_BGR2RGB), dx=1 / s, dy=1 / s,
                               x0=0.5 / s, y0=0.5 / s, hoverinfo="skip", opacity=0.55))
    t = res.track_df
    tr = t[t["x"].notna()]
    fig.add_trace(go.Scatter(x=tr.x, y=tr.y, mode="lines", line=dict(color="rgba(255,255,255,0.5)", width=2),
                             name="smoothed path", hoverinfo="skip"))
    for status, color, sym in (("detected", ACCENT, "circle"), ("manual", ACCENT2, "square"),
                               ("interpolated", "#9ca3af", "circle-open")):
        s = t[t.status == status]
        xs, ys = (s.x_raw, s.y_raw) if status != "interpolated" else (s.x, s.y)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=status,
                                 marker=dict(color=color, symbol=sym, size=8),
                                 text=[f"frame {f}, t={tt:.3f}s" for f, tt in zip(s.frame, s.time_s)]))
    if res.impact.frame is not None:
        ip = t[t.frame == res.impact.frame]
        if len(ip) and np.isfinite(ip.x.iloc[0]):
            fig.add_trace(go.Scatter(x=ip.x, y=ip.y, mode="markers", name="impact",
                                     marker=dict(color=WARN, symbol="x", size=16, line=dict(width=2))))
    fig.update_xaxes(range=[0, W], title="x (px)", scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=[H, 0], title="y (px)")
    return _style(fig, "Shuttlecock trajectory (image plane)", height=480)


def timeline_figure(res) -> go.Figure:
    t = res.track_df
    colors = t.status.map({"detected": ACCENT, "manual": ACCENT2, "interpolated": "#6b7280",
                           "not_tracked": "#1f2937"})
    fig = go.Figure(go.Bar(x=t.time_s, y=t.confidence, marker_color=colors, name="tracking confidence"))
    if res.impact.frame is not None:
        _vline(fig, res.impact.time_s, f"impact · {res.impact.confidence:.0%}")
    fig.update_yaxes(range=[0, 1.05], title="confidence"); fig.update_xaxes(title="time (s)")
    return _style(fig, "Impact timeline & tracking confidence", height=240)


def pose_figure(res) -> Optional[go.Figure]:
    df = res.pose_df
    if df is None or df.empty or not df.pose_detected.any():
        return None
    arm = {"left": "l", "right": "r"}.get(res.pose_summary.get("hitting_arm", "right"), "r")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.time_s, y=df[f"{arm}_elbow_angle"], name="elbow angle (°)",
                             line=dict(color=ACCENT, width=2)))
    fig.add_trace(go.Scatter(x=df.time_s, y=df[f"{arm}_extension"] * 100, name="arm extension (%)",
                             line=dict(color=ACCENT2, width=2)))
    fig.add_trace(go.Scatter(x=df.time_s, y=df["torso_lean_deg"], name="torso lean (°)",
                             line=dict(color="#a78bfa", width=2)))
    fig.add_trace(go.Scatter(x=df.time_s, y=df[f"{arm}_wrist_speed"] / max(res.info.width, 1) * 100,
                             name="wrist speed (% width / s)", line=dict(color="#f472b6", width=1, dash="dot"),
                             yaxis="y2"))
    if res.impact.frame is not None:
        _vline(fig, res.impact.time_s, "impact")
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, title="wrist speed"))
    fig.update_xaxes(title="time (s)")
    return _style(fig, f"Pose indicators - {res.pose_summary.get('hitting_arm', '?')} (hitting) arm")


def pose_skeleton_figure(res, frame_idx: int) -> Optional[go.Figure]:
    pose = res.poses.get(frame_idx)
    if pose is None:
        return None
    fig = go.Figure()
    k, c = pose.kpts, pose.conf
    for a, b in SKELETON:
        if c[a] > 0.3 and c[b] > 0.3:
            fig.add_trace(go.Scatter(x=[k[a][0], k[b][0]], y=[k[a][1], k[b][1]], mode="lines",
                                     line=dict(color=ACCENT, width=4), showlegend=False, hoverinfo="skip"))
    names = {v: n for n, v in KP.items()}
    ok = [i for i in KP.values() if c[i] > 0.3]
    fig.add_trace(go.Scatter(x=[k[i][0] for i in ok], y=[k[i][1] for i in ok], mode="markers",
                             marker=dict(size=9, color="white"), text=[names[i] for i in ok], showlegend=False))
    fig.update_xaxes(visible=False, scaleanchor="y"); fig.update_yaxes(visible=False, autorange="reversed")
    return _style(fig, f"Pose at frame {frame_idx}", height=420)


def performance_figure(perf: dict) -> Optional[go.Figure]:
    if not perf.get("components"):
        return None
    comps = perf["components"]
    fig = go.Figure(go.Bar(y=[c["label"] for c in comps], x=[c["contribution"] for c in comps],
                           orientation="h", marker_color=ACCENT,
                           text=[f"{c['score']:.0f}/100 × {c['effective_weight']:.0f}%" for c in comps],
                           textposition="auto"))
    fig.update_xaxes(title="points contributed to the index")
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "Smash Performance Index - component contributions", height=300)


def comparison_figure(attempts: list) -> Optional[go.Figure]:
    if len(attempts) < 1:
        return None
    names = [a["name"] for a in attempts]
    fig = go.Figure()
    spd = [a.get("post_speed_kmh") for a in attempts]
    if any(s is not None for s in spd):
        fig.add_trace(go.Bar(x=names, y=spd, name="post-impact speed (km/h)", marker_color=ACCENT))
    idx = [a.get("index") for a in attempts]
    if any(i is not None for i in idx):
        fig.add_trace(go.Bar(x=names, y=idx, name="Performance Index", marker_color=ACCENT2))
    fig.add_trace(go.Bar(x=names, y=[a["tracking_conf"] * 100 for a in attempts],
                         name="tracking confidence (%)", marker_color="#a78bfa"))
    fig.update_layout(barmode="group")
    return _style(fig, "Attempt comparison", height=380)
