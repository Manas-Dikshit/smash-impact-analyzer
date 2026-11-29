"""Player pose estimation (YOLOv8-Pose, local weights only) and pose-derived indicators.

Angles are 2-D image-plane projections from a single camera. They are *indicators*,
not true joint angles; shoulder rotation and wrist biomechanics are NOT measured.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, medfilt

import models_config

KP = {"nose": 0, "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
      "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12, "l_knee": 13, "r_knee": 14,
      "l_ankle": 15, "r_ankle": 16}
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]


class ModelMissingError(RuntimeError):
    """The pose model has not been downloaded."""


@dataclass
class PoseDetection:
    kpts: np.ndarray         # (17, 2) original-resolution pixels
    conf: np.ndarray         # (17,)
    box: Tuple[float, float, float, float]
    score: float


def pose_model_ready(model_id: str = models_config.DEFAULT_POSE_MODEL_ID) -> Tuple[bool, str]:
    return models_config.validate_model_file(models_config.get_model(model_id))


class PoseAnalyzer:
    """Loads weights from ``models/pose/`` only. Never downloads."""

    def __init__(self, model_id: str = models_config.DEFAULT_POSE_MODEL_ID,
                 device: Optional[str] = None, imgsz: int = 640, min_kpt_conf: float = 0.3):
        spec = models_config.get_model(model_id)
        ok, why = models_config.validate_model_file(spec)
        if not ok:
            raise ModelMissingError(
                f"Pose model '{spec.name}' is not available locally ({why}).\n"
                f"Expected at: {spec.local_path}\nRun:  python download.py")
        # keep every library offline BEFORE importing it
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("YOLO_OFFLINE", "true")
        from ultralytics import YOLO
        self.model = YOLO(str(spec.local_path))
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:  # noqa: BLE001
                device = "cpu"
        self.device, self.imgsz, self.min_kpt_conf = device, imgsz, min_kpt_conf

    def detect(self, frame_bgr: np.ndarray, prev_center: Optional[Tuple[float, float]] = None
               ) -> Optional[PoseDetection]:
        res = self.model.predict(frame_bgr, imgsz=self.imgsz, device=self.device,
                                 verbose=False, conf=0.25)[0]
        if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
            return None
        boxes = res.boxes.xyxy.cpu().numpy()
        bconf = res.boxes.conf.cpu().numpy()
        kxy = res.keypoints.xy.cpu().numpy()
        kcf = (res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None
               else np.ones(kxy.shape[:2]))
        H, W = frame_bgr.shape[:2]
        best, best_s = None, -1.0
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i]
            area = max(x2 - x1, 1) * max(y2 - y1, 1) / float(W * H)
            s = float(bconf[i]) * np.sqrt(area)
            if prev_center is not None:       # keep following the same player
                c = ((x1 + x2) / 2, (y1 + y2) / 2)
                s *= float(np.exp(-np.hypot(c[0] - prev_center[0], c[1] - prev_center[1]) / (0.25 * W)))
            if s > best_s:
                best, best_s = i, s
        i = best
        return PoseDetection(kxy[i], kcf[i], tuple(map(float, boxes[i])), float(bconf[i]))


# ------------------------------------------------------------- features
def _angle_at(a, b, c) -> float:
    """Interior angle at b (degrees) formed by a-b-c."""
    v1, v2 = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    n = np.hypot(*v1) * np.hypot(*v2)
    if n < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1, 1))))


def _from_down(p_from, p_to) -> float:
    """Angle of the vector from->to measured from straight-down (0=down, 180=up)."""
    d = np.asarray(p_to) - np.asarray(p_from)
    return float(np.degrees(np.arctan2(abs(d[0]), d[1])) % 360) if np.hypot(*d) > 1e-9 else np.nan


def pose_features(poses: Dict[int, Optional[PoseDetection]], frames: List[int], fps: float,
                  min_conf: float = 0.3) -> pd.DataFrame:
    rows = []
    for f in frames:
        pd_ = poses.get(f)
        row = {"frame": f, "time_s": f / fps, "pose_detected": pd_ is not None}
        if pd_ is not None:
            k, c = pd_.kpts, pd_.conf
            ok = lambda n: c[KP[n]] >= min_conf
            P = lambda n: k[KP[n]]
            for s in ("l", "r"):
                if ok(f"{s}_wrist"):
                    row[f"{s}_wrist_x"], row[f"{s}_wrist_y"] = P(f"{s}_wrist")
                if ok(f"{s}_shoulder") and ok(f"{s}_elbow") and ok(f"{s}_wrist"):
                    sh, el, wr = P(f"{s}_shoulder"), P(f"{s}_elbow"), P(f"{s}_wrist")
                    row[f"{s}_elbow_angle"] = _angle_at(sh, el, wr)
                    row[f"{s}_upper_arm_angle"] = _from_down(sh, el)
                    row[f"{s}_forearm_angle"] = _from_down(el, wr)
                    seg = np.hypot(*(sh - el)) + np.hypot(*(el - wr))
                    row[f"{s}_extension"] = float(np.hypot(*(sh - wr)) / seg) if seg > 0 else np.nan
            if ok("l_shoulder") and ok("r_shoulder"):
                row["shoulder_width_px"] = float(np.hypot(*(P("l_shoulder") - P("r_shoulder"))))
            hips = [P(n) for n in ("l_hip", "r_hip") if ok(n)]
            shs = [P(n) for n in ("l_shoulder", "r_shoulder") if ok(n)]
            if hips:
                hc = np.mean(hips, axis=0)
                row["hip_x"], row["hip_y"] = hc
                if shs:
                    sc = np.mean(shs, axis=0)
                    d = sc - hc
                    row["torso_lean_deg"] = float(np.degrees(np.arctan2(d[0], -d[1])))
            ank = [P(n) for n in ("l_ankle", "r_ankle") if ok(n)]
            if ank:
                row["ankle_y"] = float(np.mean([a[1] for a in ank]))
                if ok("nose"):
                    row["body_px"] = float(row["ankle_y"] - P("nose")[1])
        rows.append(row)
    df = pd.DataFrame(rows)
    numeric_cols = ["l_wrist_x", "l_wrist_y", "r_wrist_x", "r_wrist_y", "hip_x", "hip_y",
                    "ankle_y", "shoulder_width_px", "body_px", "torso_lean_deg"]
    numeric_cols += [f"{s}_{name}" for s in ("l", "r") for name in
                     ("elbow_angle", "upper_arm_angle", "forearm_angle", "extension")]
    for c in numeric_cols:
        if c not in df:
            df[c] = np.nan
    # light smoothing (3-tap median) to suppress single-frame keypoint jumps
    for c in [c for c in df.columns if c.endswith(("_x", "_y")) or c.endswith("_angle")
              or c.endswith("_extension")]:
        v = df[c].to_numpy(float)
        if np.isfinite(v).sum() >= 3:
            filled = pd.Series(v).interpolate(limit=3, limit_area="inside").to_numpy()
            sm = medfilt(np.nan_to_num(filled, nan=np.nanmedian(v)), 3)
            df[c] = np.where(np.isfinite(filled), sm, np.nan)
    for s in ("l", "r"):
        dx, dy = df[f"{s}_wrist_x"].diff(), df[f"{s}_wrist_y"].diff()
        df[f"{s}_wrist_speed"] = np.hypot(dx, dy) * fps
    dx, dy = df["hip_x"].diff(), df["hip_y"].diff()
    df["hip_speed"] = np.hypot(dx, dy) * fps
    return df


def summarize_pose(pose_df: pd.DataFrame, impact_frame: Optional[int], fps: float,
                   player_height_m: Optional[float] = None) -> dict:
    """Pose-derived indicators around the impact (approximate, 2-D)."""
    out: dict = dict(available=False)
    if pose_df is None or pose_df.empty or pose_df["pose_detected"].sum() < 3:
        out["reason"] = "Player pose not detected in enough frames."
        return out
    out["available"] = True
    out["pose_detection_rate"] = float(pose_df["pose_detected"].mean())
    lo = (impact_frame - int(0.3 * fps)) if impact_frame is not None else pose_df.frame.min()
    hi = (impact_frame + int(0.1 * fps)) if impact_frame is not None else pose_df.frame.max()
    win = pose_df[(pose_df.frame >= lo) & (pose_df.frame <= hi)]
    peaks = {s: np.nanmax(win[f"{s}_wrist_speed"].to_numpy(float))
             if win[f"{s}_wrist_speed"].notna().any() else -1 for s in ("l", "r")}
    arm = max(peaks, key=peaks.get) if max(peaks.values()) > 0 else "r"
    out["hitting_arm"] = {"l": "left", "r": "right"}[arm]
    out["peak_wrist_speed_px_s"] = float(peaks[arm]) if peaks[arm] > 0 else None
    if impact_frame is not None:
        near = pose_df.iloc[(pose_df.frame - impact_frame).abs().argsort()[:3]]
        for key in ("elbow_angle", "extension", "upper_arm_angle", "forearm_angle"):
            v = near[f"{arm}_{key}"].dropna()
            out[f"{key}_at_impact"] = float(v.iloc[0]) if len(v) else None
        v = near["torso_lean_deg"].dropna()
        out["torso_lean_deg_at_impact"] = float(v.iloc[0]) if len(v) else None
    else:
        ext = pose_df[f"{arm}_extension"].dropna()
        out["extension_at_impact"] = float(ext.max()) if len(ext) else None
    body = pose_df["body_px"].dropna()
    hip = pose_df["hip_y"].dropna()
    if len(body) and len(hip):
        out["body_height_px"] = float(body.median())
        out["hip_vertical_range_px"] = float(hip.max() - hip.min())
        out["hip_range_rel_body"] = float((hip.max() - hip.min()) / body.median())
        out["hip_path_px"] = float(np.nansum(np.hypot(pose_df["hip_x"].diff(), pose_df["hip_y"].diff())))
    ank = pose_df["ankle_y"].dropna()
    if len(ank) >= 5 and len(body) and player_height_m:
        base = float(np.percentile(ank, 90))            # standing ankle level (lower in image)
        rise_px = base - float(ank.min())
        scale = (0.92 * player_height_m) / float(body.median())   # nose->ankle ~ 92 % of height
        out["jump_height_m_approx"] = max(rise_px * scale, 0.0)
        out["jump_note"] = ("Approximate: ankle rise scaled by the entered player height; "
                            "affected by camera angle and keypoint noise.")
    return out
