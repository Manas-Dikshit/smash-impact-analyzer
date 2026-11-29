"""Smash Impact Analyzer - Streamlit front-end. All numbers come from src/ (real video analysis)."""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import models_config                                          # noqa: E402
from src import report_generator as rg                        # noqa: E402
from src import visualizer as viz                             # noqa: E402
from src.court_calibration import Calibration, CalibrationError  # noqa: E402
from src.pipeline import AnalysisParams, AnalysisResult, recompute, run_analysis  # noqa: E402
from src.pose_analyzer import ModelMissingError, PoseAnalyzer, pose_model_ready  # noqa: E402
from src.shuttle_detector import DetectorParams  # noqa: E402
from src.shuttle_tracker import TrackerParams  # noqa: E402
from src.video_processor import (VideoError, bgr_to_rgb, open_video_info, read_frame,  # noqa: E402
                                 save_upload)

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAVE_CLICK = True
except Exception:  # noqa: BLE001
    HAVE_CLICK = False

OUT_DIR = ROOT / "outputs"
UPLOAD_DIR = OUT_DIR / "uploads"

st.set_page_config(page_title="Smash Impact Analyzer", page_icon="🏸", layout="wide")
st.markdown("""
<style>
 .block-container {padding-top: 1.6rem; max-width: 1500px;}
 [data-testid="stMetric"] {background:#161b22; border:1px solid #232a33; border-radius:10px; padding:12px 14px;}
 [data-testid="stMetricLabel"] p {font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; opacity:.7;}
 [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
 h1,h2,h3 {letter-spacing:-.01em;}
 .small {opacity:.7; font-size:.85rem;}
 .tag {display:inline-block; padding:1px 8px; border-radius:999px; font-size:.75rem; border:1px solid #2dd4bf; color:#2dd4bf;}
</style>""", unsafe_allow_html=True)

ss = st.session_state
for k, v in dict(result=None, attempts=[], calib=Calibration.none(), calib_pts=[], last_click={},
                 video_key=None).items():
    ss.setdefault(k, v)


# --------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def video_bytes(path: str) -> bytes:
    return Path(path).read_bytes()


@st.cache_resource(show_spinner="Loading pose model from models/pose/ …")
def load_pose():
    return PoseAnalyzer()          # local files only; raises ModelMissingError if absent


def get_pose():
    try:
        return load_pose(), None
    except ModelMissingError as e:
        return None, str(e)
    except Exception as e:  # noqa: BLE001
        return None, f"Pose model failed to load: {e}"


def click_image(rgb: np.ndarray, key: str, width: int = 900):
    """Show an image; return a *new* click as original-resolution (x, y) or None."""
    if not HAVE_CLICK:
        st.image(rgb, use_container_width=True)
        return None
    from PIL import Image
    h, w = rgb.shape[:2]
    dw = min(width, w)
    val = streamlit_image_coordinates(Image.fromarray(rgb), key=key, width=dw)
    if not val:
        return None
    sig = (val["x"], val["y"], val.get("unix_time"))
    if ss.last_click.get(key) == sig:
        return None
    ss.last_click[key] = sig
    return float(val["x"] * w / val["width"]), float(val["y"] * h / val["height"])


def fmt(v, spec=".1f", unit="", na="n/a"):
    return na if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:{spec}}{unit}"


# --------------------------------------------------------------- sidebar
with st.sidebar:
    logo = ROOT / "assets" / "logo.png"
    if logo.exists():
        st.image(str(logo), width=72)
    st.markdown("## Smash Impact Analyzer")
    st.caption("Computer-vision analysis of badminton smashes")
    up = st.file_uploader("Upload video (5–15 s)", type=["mp4", "avi", "mov", "mkv", "m4v"])

    st.markdown("### Analysis settings")
    fps_override = st.number_input("Real capture FPS (0 = use file value)", 0.0, 1000.0, 0.0, 1.0,
                                   help="Set this for slow-motion exports (e.g. 240 fps footage saved "
                                        "as 30 fps). A wrong value scales every speed.")
    sens = st.select_slider("Shuttle detection sensitivity", ["Low", "Medium", "High"], "Medium")
    with st.expander("Advanced tracking (real footage)"):
        min_blob = st.number_input("Min shuttle blob area (px)", 1, 200, 3,
                                   help="Raise this if players or court lines become false candidates.")
        max_stretch = st.slider("Max blob elongation", 2.0, 30.0, 12.0, 0.5,
                                help="Lower this if long streaks are being tracked as the shuttle.")
        gate_pct = st.slider("Association gate (% frame width)", 0.5, 12.0, 3.0, 0.5,
                             help="Raise this if the shuttle is lost between frames.")
        miss_gap = st.slider("Max missed frames in a track", 0, 10, 3, 1)
    use_pose = st.checkbox("Player pose analysis", True)
    pose_stride = st.select_slider("Pose every N frames", [1, 2, 3, 4], 1) if use_pose else 1
    height_cm = st.number_input("Player height (cm, for approx. jump height)", 0, 230, 0, 1)

    st.markdown("### Calibration")
    cal_mode = st.radio("Mode", ["None (pixels only)", "Known length", "Court corners (4 points)"],
                        help="Needed for m/s and km/h.")
    ref_len = st.number_input("Known length (m)", 0.1, 20.0, 1.0, 0.1) if cal_mode == "Known length" else None
    court_w = (st.radio("Court width", ["Doubles 6.10 m", "Singles 5.18 m"], horizontal=True)
               if cal_mode.startswith("Court") else None)

    st.markdown("### Model status")
    ok, why = pose_model_ready()
    if ok:
        st.success("Pose model ready (offline)", icon="✅")
    else:
        st.error(f"Pose model missing: {why}", icon="⚠️")
        st.code("python download.py", language="powershell")
        st.caption("Shuttle tracking works without it; pose analysis is skipped.")

# --------------------------------------------------------------- landing
if up is None:
    st.title("Smash Impact Analyzer")
    st.markdown("**Upload a short badminton video** in the sidebar to estimate shuttlecock speed after "
                "impact, trace its trajectory, locate the impact frame and analyse the player's pose.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("##### Record for best results\n- Fixed camera / tripod\n- 120–240 fps if possible\n"
                "- Side-on view, whole rally space in frame\n- Good light, plain background")
    c2.markdown("##### How speed is computed\nLeast-squares fits over several frames after impact "
                "(never a single noisy frame pair). m/s and km/h appear **only** after calibration.")
    c3.markdown("##### Honest limits\nSingle camera ≠ 3-D radar. Drag slows the shuttle within "
                "milliseconds, so low-fps video can miss the true initial speed.")
    st.stop()

try:
    path = save_upload(up.getvalue(), up.name, UPLOAD_DIR)
    info = open_video_info(path, fps_override or None)
except VideoError as e:
    st.error(f"Cannot use this video: {e}")
    st.stop()
except Exception as e:  # noqa: BLE001
    st.error(f"Unexpected problem reading the video: {e}")
    st.stop()

vkey = (str(path), info.fps)
if ss.video_key != vkey:                      # new video: reset per-video state
    ss.video_key, ss.result, ss.calib, ss.calib_pts, ss.last_click = vkey, None, Calibration.none(), [], {}

tab_setup, tab_res, tab_fix, tab_cmp = st.tabs(["① Setup", "② Analysis", "③ Corrections", "④ Compare & export"])

# --------------------------------------------------------------- setup
with tab_setup:
    m = st.columns(5)
    m[0].metric("Frame rate", f"{info.fps:g} fps")
    m[1].metric("Frames", info.frame_count)
    m[2].metric("Duration", f"{info.duration_s:.2f} s")
    m[3].metric("Resolution", f"{info.width}×{info.height}")
    m[4].metric("Container fps", f"{info.container_fps:g}")
    for w in info.warnings:
        st.warning(w, icon="⚠️")
    if info.duration_s > 30:
        st.warning("Long video: select a short segment around the smash (5–15 s works best).")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Original video")
        st.video(video_bytes(str(path)))
    with right:
        st.markdown("#### Analysis segment")
        step = round(1.0 / info.fps, 4)
        seg = st.slider("Segment (s)", 0.0, float(info.duration_s),
                        (0.0, float(min(info.duration_s, 15.0))), step=step)
        s_frame = int(round(seg[0] * info.fps)); e_frame = min(int(round(seg[1] * info.fps)), info.frame_count - 1)
        st.caption(f"Frames {s_frame}–{e_frame} ({e_frame - s_frame + 1} frames)")
        with st.expander("Optional region of interest (limits shuttle search)"):
            use_roi = st.checkbox("Use ROI", False)
            rc = st.columns(4)
            rx = rc[0].number_input("x", 0, info.width, 0); ry = rc[1].number_input("y", 0, info.height, 0)
            rw = rc[2].number_input("w", 1, info.width, info.width); rh = rc[3].number_input("h", 1, info.height, info.height)

    if cal_mode != "None (pixels only)":
        st.markdown("#### Calibration")
        need = 2 if cal_mode == "Known length" else 4
        hint = ("Click the two ends of an object of known length lying in the plane of the shot "
                "(e.g. a court line segment or the net post height difference)." if need == 2 else
                "Click the court corners in this order: **near-left → near-right → far-right → far-left**.")
        st.info(hint)
        cframe_idx = st.slider("Reference frame", 0, info.frame_count - 1, s_frame)
        base = read_frame(path, cframe_idx)
        if base is not None:
            canvas = bgr_to_rgb(base).copy()
            if need == 4 and len(ss.calib_pts) == 4:
                p = [(int(x), int(y)) for x, y in ss.calib_pts]
                mid = lambda a, b: ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
                for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
                    cv2.line(canvas, p[a], p[b], (45, 212, 191), 2, cv2.LINE_AA)
                cv2.line(canvas, mid(p[0], p[1]), mid(p[3], p[2]), (45, 212, 191), 2, cv2.LINE_AA)
                cv2.line(canvas, mid(p[0], p[3]), mid(p[1], p[2]), (245, 158, 11), 2, cv2.LINE_AA)
            for i, (x, y) in enumerate(ss.calib_pts):
                cv2.circle(canvas, (int(x), int(y)), max(6, info.width // 200), (255, 80, 80), -1)
                cv2.putText(canvas, str(i + 1), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            max(0.8, info.width / 1400), (255, 255, 0), 2)
            click = click_image(canvas, "calib_click")
            if click and len(ss.calib_pts) < need:
                ss.calib_pts.append(click); st.rerun()
        if not HAVE_CLICK:
            st.caption("Install `streamlit-image-coordinates` for click selection; or type coordinates:")
            cc = st.columns(3)
            nx = cc[0].number_input("x", 0.0, float(info.width)); ny = cc[1].number_input("y", 0.0, float(info.height))
            if cc[2].button("Add point") and len(ss.calib_pts) < need:
                ss.calib_pts.append((nx, ny)); st.rerun()
        b = st.columns(3)
        if b[0].button("Clear points"):
            ss.calib_pts, ss.calib = [], Calibration.none(); st.rerun()
        st.write(f"Points: {len(ss.calib_pts)}/{need}  " + ", ".join(f"({x:.0f},{y:.0f})" for x, y in ss.calib_pts))
        if len(ss.calib_pts) == need:
            try:
                ss.calib = (Calibration.from_scale(ss.calib_pts[0], ss.calib_pts[1], ref_len) if need == 2
                            else Calibration.from_court_corners(ss.calib_pts, 6.10 if court_w.startswith("Doubles") else 5.18))
                st.success(f"Calibration active: {ss.calib.note}")
            except CalibrationError as e:
                ss.calib = Calibration.none(); st.error(f"Calibration failed: {e}")
        else:
            ss.calib = Calibration.none()
    else:
        ss.calib = Calibration.none()
        st.info("No calibration: speeds will be reported in **pixels/second only**. "
                "m/s and km/h need a calibration.")

    st.markdown("---")
    if st.button("▶ Run analysis", type="primary", use_container_width=True):
        pose, pose_err = (get_pose() if use_pose else (None, None))
        if use_pose and pose is None:
            st.warning(f"{pose_err}\n\nContinuing without pose analysis.")
        roi = (int(rx), int(ry), int(rw), int(rh)) if use_roi else None
        detector = DetectorParams.from_sensitivity(sens, roi=roi, min_area=min_blob,
                                                   max_elongation=max_stretch)
        tracker = TrackerParams(gate_base_frac=gate_pct / 100.0, max_gap=miss_gap)
        params = AnalysisParams(start_frame=s_frame, end_frame=e_frame, fps_override=fps_override or None,
                                sensitivity=sens, roi=roi, detector_params=detector, tracker_params=tracker,
                                use_pose=use_pose, pose_stride=pose_stride,
                                player_height_m=(height_cm / 100.0) if height_cm else None)
        bar = st.progress(0.0, text="Starting…")
        try:
            ss.result = run_analysis(str(path), params, ss.calib, pose,
                                     lambda f, msg: bar.progress(min(max(f, 0.0), 1.0), text=msg))
            bar.empty()
            st.success("Analysis complete - open the **② Analysis** tab.")
        except (VideoError, ValueError) as e:
            bar.empty(); st.error(f"Analysis failed: {e}  — adjust the segment/settings and retry.")
        except Exception as e:  # noqa: BLE001
            bar.empty(); st.error(f"Unexpected error: {e}")
            with st.expander("Details"):
                st.code(traceback.format_exc())

res: AnalysisResult | None = ss.result

# --------------------------------------------------------------- analysis
with tab_res:
    if res is None:
        st.info("Run the analysis from the Setup tab.")
    else:
        sp, im = res.speed, res.impact
        if res.calibration.describe() != ss.calib.describe():
            st.warning("Calibration changed since the analysis - re-run to update the speeds.")
        c = st.columns(6)
        if sp.calibrated and sp.reliable:
            c[0].metric("Post-impact speed", f"{sp.post_speed_ms:.1f} m/s")
            c[1].metric("Speed (km/h)", f"{sp.post_speed_kmh:.0f}")
        elif sp.reliable:
            c[0].metric("Post-impact speed", f"{sp.post_speed_px_s:.0f} px/s")
            c[1].metric("Speed (km/h)", "needs calibration")
        else:
            c[0].metric("Post-impact speed", "not reliable"); c[1].metric("Speed (km/h)", "n/a")
        c[2].metric("Impact", fmt(im.time_s, ".3f", " s"), im.method)
        mx = (f"{sp.max_speed_ms:.1f} m/s" if sp.calibrated and sp.max_speed else
              fmt(sp.max_speed, ".0f", " px/s"))
        c[3].metric("Max tracked speed", mx)
        c[4].metric("Tracking confidence", f"{res.tracking_conf:.0%}", f"{res.detection_ratio:.0%} measured")
        pf = res.performance
        c[5].metric("Performance index", fmt(pf["index"], ".0f", " /100") if pf["index"] is not None else "incomplete",
                    pf["status"])
        for w in res.warnings:
            st.warning(w.replace("[auto] ", ""), icon="⚠️")
        for r in sp.reasons:
            st.caption(f"ℹ️ {r}")

        st.plotly_chart(viz.timeline_figure(res), use_container_width=True)

        st.markdown("#### Annotated video")
        a, b = st.columns([3, 2])
        with a:
            f0, f1 = res.frames[0], res.frames[-1]
            idx = st.slider("Frame", f0, f1, int(im.frame) if im.frame is not None else f0, key="view_frame")
            fr = read_frame(path, idx)
            if fr is not None:
                st.image(bgr_to_rgb(viz.annotate_frame(fr, res, idx)), use_container_width=True)
            else:
                st.error("Could not read this frame.")
            st.caption("🟩 auto-detected · 🟧 manually marked · ⬜ interpolated · ✖ impact")
            if st.button("Render annotated MP4"):
                pb = st.progress(0.0, text="Rendering…")
                try:
                    outp = viz.render_annotated_video(str(path), res, str(OUT_DIR / f"{Path(path).stem}_annotated.mp4"),
                                                      progress=lambda x: pb.progress(x, text="Rendering…"))
                    pb.empty(); st.video(Path(outp).read_bytes())
                    st.download_button("Download annotated video", Path(outp).read_bytes(), Path(outp).name, "video/mp4")
                except Exception as e:  # noqa: BLE001
                    pb.empty(); st.error(f"Rendering failed: {e}")
        with b:
            st.plotly_chart(viz.trajectory_figure(res, read_frame(path, im.frame if im.frame is not None else res.frames[0])),
                            use_container_width=True)

        g1, g2 = st.columns(2)
        g1.plotly_chart(viz.speed_figure(res), use_container_width=True)
        g2.plotly_chart(viz.position_figure(res), use_container_width=True)

        st.markdown("#### Player pose")
        pfig = viz.pose_figure(res)
        if pfig is None:
            st.info(res.pose_summary.get("reason", "Pose analysis was not run or found no player."))
        else:
            p1, p2 = st.columns([2, 1])
            p1.plotly_chart(pfig, use_container_width=True)
            sk = viz.pose_skeleton_figure(res, im.frame if im.frame in res.poses else idx)
            if sk is not None:
                p2.plotly_chart(sk, use_container_width=True)
            ps = res.pose_summary
            q = st.columns(5)
            q[0].metric("Hitting arm", ps.get("hitting_arm", "n/a"))
            q[1].metric("Elbow angle @ impact", fmt(ps.get("elbow_angle_at_impact"), ".0f", "°"))
            q[2].metric("Arm extension @ impact", fmt(ps.get("extension_at_impact"), ".2f"))
            q[3].metric("Torso lean @ impact", fmt(ps.get("torso_lean_deg_at_impact"), ".0f", "°"))
            q[4].metric("Jump height (approx.)", fmt(ps.get("jump_height_m_approx"), ".2f", " m"))
            st.caption("Pose values are 2-D image-plane indicators from a single camera - not true joint "
                       "angles, shoulder rotation or wrist biomechanics.")

        st.markdown("#### Smash Performance Index")
        if pf["index"] is None:
            st.warning("Analysis incomplete - no index generated. " + " ".join(pf["reasons"]))
        else:
            st.plotly_chart(viz.performance_figure(pf), use_container_width=True)
            st.dataframe(pd.DataFrame([{"component": x["label"], "value": f"{x['value']:.2f} {x['unit']}",
                                        "score /100": round(x["score"], 1), "weight %": round(x["effective_weight"], 1),
                                        "points": round(x["contribution"], 1), "mapping": x["anchors"]}
                                       for x in pf["components"]]), hide_index=True, use_container_width=True)
            for r in pf["reasons"]:
                st.caption(f"ℹ️ {r}")
        st.caption(pf["disclaimer"])

        with st.expander("Speed details & scientific limitations"):
            st.json({k: v for k, v in sp.to_dict().items() if v is not None})
            st.markdown("\n".join(f"- {x}" for x in rg.LIMITATIONS))

# --------------------------------------------------------------- corrections
with tab_fix:
    if res is None:
        st.info("Run the analysis first.")
    else:
        st.markdown("Add or remove shuttlecock points, or set the impact frame yourself. Manual points are "
                    "shown in orange and flagged `manual` in the report.")
        cf = st.slider("Frame to correct", res.frames[0], res.frames[-1],
                       int(res.impact.frame) if res.impact.frame is not None else res.frames[0], key="fix_frame")
        fr = read_frame(path, cf)
        if fr is not None:
            canvas = bgr_to_rgb(viz.annotate_frame(fr, res, cf, show_pose=False))
            click = click_image(canvas, f"fix_click", width=1000)
            if click:
                mp = dict(res.manual_points); mp[cf] = click
                recompute(res, manual_points=mp); st.rerun()
        if not HAVE_CLICK:
            cc = st.columns(3)
            nx = cc[0].number_input("x (px)", 0.0, float(info.width), key="mx"); ny = cc[1].number_input("y (px)", 0.0, float(info.height), key="my")
            if cc[2].button("Mark shuttle here"):
                mp = dict(res.manual_points); mp[cf] = (nx, ny); recompute(res, manual_points=mp); st.rerun()
        row = res.track_df[res.track_df.frame == cf]
        st.caption(f"Frame {cf}: status = **{row.status.iloc[0] if len(row) else 'n/a'}** (click the image to mark the shuttle here)")
        b = st.columns(4)
        if b[0].button("Reject auto point on this frame"):
            recompute(res, rejected=sorted(set(res.rejected) | {cf})); st.rerun()
        if b[1].button("Remove manual point on this frame"):
            mp = dict(res.manual_points); mp.pop(cf, None); recompute(res, manual_points=mp); st.rerun()
        if b[2].button("Clear all corrections"):
            recompute(res, manual_points={}, rejected=[], manual_impact=None, use_auto=True); st.rerun()
        ign = b[3].checkbox("Ignore ALL auto detections", not res.use_auto)
        if ign == res.use_auto:
            recompute(res, use_auto=not ign); st.rerun()
        st.markdown("##### Impact frame")
        ic = st.columns([1, 1, 2])
        mi = ic[0].number_input("Impact frame", res.frames[0], res.frames[-1],
                                int(res.impact.frame) if res.impact.frame is not None else cf)
        if ic[1].button("Use this impact frame"):
            recompute(res, manual_impact=int(mi)); st.rerun()
        if ic[1].button("Back to automatic") and res.manual_impact is not None:
            recompute(res, manual_impact=None); st.rerun()
        ic[2].write(f"Current: frame {res.impact.frame} · {res.impact.method} · confidence {res.impact.confidence:.0%}")
        if res.manual_points or res.rejected:
            st.dataframe(pd.DataFrame([dict(frame=f, x=x, y=y, source="manual") for f, (x, y) in sorted(res.manual_points.items())]
                                      + [dict(frame=f, x=None, y=None, source="auto point rejected") for f in res.rejected]),
                         hide_index=True)

# --------------------------------------------------------------- compare / export
with tab_cmp:
    if res is None:
        st.info("Run the analysis first.")
    else:
        n = st.text_input("Attempt name", f"Smash {len(ss.attempts) + 1}")
        if st.button("➕ Save current analysis as an attempt"):
            sp = res.speed
            ss.attempts.append(dict(name=n, video=Path(path).name, post_speed_kmh=sp.post_speed_kmh,
                                    post_speed_ms=sp.post_speed_ms, post_speed_px_s=sp.post_speed_px_s,
                                    index=res.performance["index"], tracking_conf=res.tracking_conf,
                                    impact_time=res.impact.time_s, calibrated=sp.calibrated,
                                    extension=res.pose_summary.get("extension_at_impact")))
        if ss.attempts:
            fig = viz.comparison_figure(ss.attempts)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(pd.DataFrame(ss.attempts), hide_index=True, use_container_width=True)
            if any(a["calibrated"] != ss.attempts[0]["calibrated"] for a in ss.attempts):
                st.warning("Attempts use different calibrations - compare speeds with care.")
            if st.button("Clear attempts"):
                ss.attempts = []; st.rerun()
        else:
            st.caption("Save two or more attempts to compare them.")

        st.markdown("#### Export")
        try:
            e = st.columns(4)
            e[0].download_button("⬇ CSV (per frame)", rg.to_csv_bytes(res), "smash_analysis.csv", "text/csv")
            e[1].download_button("⬇ JSON (full report)", rg.to_json_bytes(res), "smash_analysis.json", "application/json")
            if e[2].button("Save to outputs/ (CSV+JSON+PNG)"):
                p = rg.save_report(res, OUT_DIR, Path(path).stem)
                p["png"] = rg.save_static_plots(res, OUT_DIR, Path(path).stem)
                st.success("Saved: " + ", ".join(p.values()))
        except Exception as ex:  # noqa: BLE001
            st.error(f"Report export failed: {ex}")
