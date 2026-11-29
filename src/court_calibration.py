"""Image -> court-plane calibration (scale or planar homography)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

COURT_LENGTH_M = 13.40
COURT_DOUBLES_WIDTH_M = 6.10
COURT_SINGLES_WIDTH_M = 5.18


class CalibrationError(ValueError):
    pass


@dataclass
class Calibration:
    kind: str = "none"                       # "none" | "scale" | "homography"
    meters_per_pixel: Optional[float] = None
    homography: Optional[np.ndarray] = None  # 3x3, image px -> court metres
    image_points: List[Tuple[float, float]] = field(default_factory=list)
    world_points: List[Tuple[float, float]] = field(default_factory=list)
    note: str = ""

    @property
    def is_calibrated(self) -> bool:
        return self.kind in ("scale", "homography")

    # ---- constructors -------------------------------------------------
    @staticmethod
    def none() -> "Calibration":
        return Calibration()

    @staticmethod
    def from_scale(p1, p2, length_m: float) -> "Calibration":
        d = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if d < 5:
            raise CalibrationError("The two reference points are too close together.")
        if length_m <= 0:
            raise CalibrationError("Reference length must be positive.")
        return Calibration("scale", meters_per_pixel=length_m / d,
                           image_points=[tuple(p1), tuple(p2)],
                           note=f"{length_m:g} m spans {d:.1f} px. Valid only for motion in "
                                "the same plane / distance as the reference.")

    @staticmethod
    def from_homography(image_pts: Sequence, world_pts: Sequence, note: str = "") -> "Calibration":
        img = np.asarray(image_pts, dtype=np.float32)
        wld = np.asarray(world_pts, dtype=np.float32)
        if img.shape != wld.shape or img.ndim != 2 or img.shape[0] < 4:
            raise CalibrationError("Need at least 4 matching image/court point pairs.")
        if _polygon_area(img) < 100 or _polygon_area(wld) < 1e-6:
            raise CalibrationError("Calibration points are degenerate (collinear or overlapping).")
        if img.shape[0] == 4:
            H = cv2.getPerspectiveTransform(img, wld)
        else:
            H, _ = cv2.findHomography(img, wld, method=0)
        if H is None or not np.all(np.isfinite(H)):
            raise CalibrationError("Could not compute a valid homography from these points.")
        return Calibration("homography", homography=H.astype(float),
                           image_points=[tuple(map(float, p)) for p in img],
                           world_points=[tuple(map(float, p)) for p in wld],
                           note=note or "Ground-plane homography. A shuttle in the air is "
                                        "projected onto the floor along the line of sight, so "
                                        "speeds are approximate.")

    @staticmethod
    def from_court_corners(image_pts: Sequence, width_m: float = COURT_DOUBLES_WIDTH_M,
                           length_m: float = COURT_LENGTH_M) -> "Calibration":
        """Four clicks: near-left, near-right, far-right, far-left court corners."""
        world = [(0, 0), (width_m, 0), (width_m, length_m), (0, length_m)]
        return Calibration.from_homography(
            image_pts, world,
            note=f"Court corners ({width_m:g} x {length_m:g} m). Ground-plane homography; "
                 "airborne shuttle speeds are approximate.")

    # ---- transforms ---------------------------------------------------
    def to_world(self, pts) -> np.ndarray:
        """Image pixels (N,2) -> metres (N,2). NaNs are preserved."""
        a = np.asarray(pts, dtype=float).reshape(-1, 2)
        if self.kind == "scale":
            return a * self.meters_per_pixel
        if self.kind == "homography":
            out = np.full_like(a, np.nan)
            ok = np.isfinite(a).all(axis=1)
            if ok.any():
                src = a[ok].astype(np.float32).reshape(-1, 1, 2)
                out[ok] = cv2.perspectiveTransform(src, self.homography).reshape(-1, 2)
            return out
        raise CalibrationError("No calibration available.")

    def local_scale(self, pt) -> Optional[float]:
        """Approximate metres per pixel near a point."""
        if self.kind == "scale":
            return self.meters_per_pixel
        if self.kind == "homography":
            p = np.array([pt, (pt[0] + 1, pt[1]), (pt[0], pt[1] + 1)], dtype=float)
            w = self.to_world(p)
            return float(0.5 * (np.hypot(*(w[1] - w[0])) + np.hypot(*(w[2] - w[0]))))
        return None

    def reprojection_error_m(self) -> Optional[float]:
        if self.kind != "homography":
            return None
        w = self.to_world(np.asarray(self.image_points))
        return float(np.mean(np.linalg.norm(w - np.asarray(self.world_points), axis=1)))

    def describe(self) -> dict:
        d = dict(kind=self.kind, note=self.note)
        if self.kind == "scale":
            d["meters_per_pixel"] = self.meters_per_pixel
        if self.kind == "homography":
            d["homography"] = self.homography.tolist()
            d["reprojection_error_m"] = self.reprojection_error_m()
            d["image_points"] = self.image_points
            d["world_points"] = self.world_points
        return d


def _polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
