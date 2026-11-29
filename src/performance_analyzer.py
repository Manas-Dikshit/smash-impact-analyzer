"""Experimental Smash Performance Index (0-100) - transparent, NOT a validated standard.

Each component is mapped linearly to 0-100 with the stated anchors and weighted.
Speed is mandatory: without a reliable calibrated speed the analysis is reported as
*incomplete* and no index is produced. Missing optional components (e.g. pose) are
excluded and the remaining weights are renormalised, which is stated in the output.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

WEIGHTS = {"speed": 40, "arm_extension": 20, "tracking": 15, "trajectory": 15, "body_movement": 10}
SPEED_ANCHORS_KMH = (0.0, 300.0)      # 0 km/h -> 0 points, 300 km/h -> 100 points
EXTENSION_ANCHORS = (0.60, 1.00)      # shoulder-wrist / (upper arm + forearm)
DESCENT_ANCHORS_DEG = (0.0, 30.0)     # post-impact angle below horizontal (image plane)
BODY_ANCHORS = (0.0, 0.15)            # hip vertical range / body height


def _lin(v: float, lo: float, hi: float) -> float:
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0) * 100.0)


def descent_angle_deg(vx: float, vy: float) -> float:
    """Angle below horizontal in the image (y grows downward). Negative = rising."""
    return float(np.degrees(np.arctan2(vy, abs(vx) + 1e-9)))


def compute_index(speed_metrics, tracking_conf: float, pose_summary: Optional[dict],
                  post_velocity_px: Optional[tuple]) -> dict:
    comps: List[dict] = []
    reasons: List[str] = []

    sp_kmh = speed_metrics.post_speed_kmh if speed_metrics is not None else None
    if sp_kmh is None or not speed_metrics.reliable:
        reasons.append("A reliable, calibrated post-impact speed is required for the index "
                       "(calibrate the court / a known length and make sure the shuttle is "
                       "tracked right after impact).")
        return dict(status="incomplete", index=None, components=comps, reasons=reasons,
                    disclaimer=_DISCLAIMER)

    comps.append(dict(name="speed", label="Post-impact speed", value=sp_kmh, unit="km/h",
                      score=_lin(sp_kmh, *SPEED_ANCHORS_KMH), weight=WEIGHTS["speed"],
                      anchors=f"{SPEED_ANCHORS_KMH[0]:.0f} -> 0 pts, {SPEED_ANCHORS_KMH[1]:.0f} -> 100 pts"))
    comps.append(dict(name="tracking", label="Tracking reliability", value=tracking_conf * 100,
                      unit="%", score=float(np.clip(tracking_conf, 0, 1) * 100),
                      weight=WEIGHTS["tracking"], anchors="mean per-frame confidence"))

    ext = pose_summary.get("extension_at_impact") if pose_summary else None
    if ext is not None:
        comps.append(dict(name="arm_extension", label="Arm extension at impact", value=ext,
                          unit="ratio", score=_lin(ext, *EXTENSION_ANCHORS),
                          weight=WEIGHTS["arm_extension"],
                          anchors=f"{EXTENSION_ANCHORS[0]} -> 0 pts, {EXTENSION_ANCHORS[1]} -> 100 pts"))
    else:
        reasons.append("Arm extension unavailable (pose missing at impact) - excluded.")
    rel = pose_summary.get("hip_range_rel_body") if pose_summary else None
    if rel is not None:
        comps.append(dict(name="body_movement", label="Body movement (hip vertical range)",
                          value=rel, unit="x body height", score=_lin(rel, *BODY_ANCHORS),
                          weight=WEIGHTS["body_movement"],
                          anchors=f"{BODY_ANCHORS[0]} -> 0 pts, {BODY_ANCHORS[1]} -> 100 pts"))
    else:
        reasons.append("Body movement unavailable (pose) - excluded.")
    if post_velocity_px is not None:
        ang = descent_angle_deg(*post_velocity_px)
        comps.append(dict(name="trajectory", label="Downward trajectory angle (image plane)",
                          value=ang, unit="deg", score=_lin(ang, *DESCENT_ANCHORS_DEG),
                          weight=WEIGHTS["trajectory"],
                          anchors=f"{DESCENT_ANCHORS_DEG[0]:.0f}° -> 0 pts, {DESCENT_ANCHORS_DEG[1]:.0f}° -> 100 pts"))
    else:
        reasons.append("Trajectory angle unavailable - excluded.")

    wsum = sum(c["weight"] for c in comps)
    for c in comps:
        c["effective_weight"] = c["weight"] / wsum * 100
        c["contribution"] = c["score"] * c["weight"] / wsum
    index = float(sum(c["contribution"] for c in comps))
    status = "complete" if len(comps) == len(WEIGHTS) else "partial"
    if status == "partial":
        reasons.append("Index computed from available components only; weights renormalised.")
    return dict(status=status, index=index, components=comps, reasons=reasons,
                disclaimer=_DISCLAIMER)


_DISCLAIMER = ("Experimental index for comparing attempts within this tool. Anchors are "
               "arbitrary design choices, not a scientifically validated athletic standard.")
