"""Shuttlecock candidate detection with classical OpenCV motion analysis.

Pipeline per frame t (all on a down-scaled grayscale copy):
  1. three-frame differencing  M = min(|I_t - I_{t-1}|, |I_{t+1} - I_t|) > threshold
     (keeps only pixels that changed both *into* and *out of* frame t, i.e. the object
     as it is at time t, not its ghost at t-1 / t+1)
  2. MOG2 background subtraction as a second motion cue (score term)
  3. connected components -> contour/blob filtering (area, aspect ratio, fill)
  4. local contrast against a surrounding ring (a shuttle is a small bright/dark blob)
Candidates are *not* a track; ``shuttle_tracker`` links them over time.
Assumes a static camera (tripod). Handheld footage will create many false candidates.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

SENSITIVITY_TO_THRESHOLD = {"Low": 32, "Medium": 22, "High": 14}


@dataclass
class Candidate:
    x: float            # original-resolution pixel coordinates
    y: float
    area: float         # in processing pixels
    score: float        # 0..1
    contrast: float     # signed: blob mean - ring mean (gray levels)
    elongation: float   # long side / short side of the min-area rectangle


@dataclass
class DetectorParams:
    proc_width: int = 960
    diff_threshold: int = 22
    min_area: int = 3
    max_area_frac: float = 0.0012      # of processing frame area
    max_elongation: float = 12.0
    min_fill: float = 0.15
    max_candidates: int = 12
    roi: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h in original pixels

    @staticmethod
    def from_sensitivity(level: str, **kw) -> "DetectorParams":
        return DetectorParams(diff_threshold=SENSITIVITY_TO_THRESHOLD.get(level, 22), **kw)


class ShuttleDetector:
    def __init__(self, frame_size: Tuple[int, int], params: Optional[DetectorParams] = None):
        self.params = params or DetectorParams()
        w, h = frame_size
        self.scale = min(1.0, self.params.proc_width / float(w))
        self.pw, self.ph = int(round(w * self.scale)), int(round(h * self.scale))
        self.max_area = self.params.max_area_frac * self.pw * self.ph
        self._kernel = np.ones((3, 3), np.uint8)
        self._roi_mask = None
        if self.params.roi:
            x, y, rw, rh = self.params.roi
            m = np.zeros((self.ph, self.pw), np.uint8)
            m[int(y * self.scale):int((y + rh) * self.scale),
              int(x * self.scale):int((x + rw) * self.scale)] = 255
            self._roi_mask = m

    def _prep(self, frame: np.ndarray) -> np.ndarray:
        if self.scale < 1.0:
            frame = cv2.resize(frame, (self.pw, self.ph), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return cv2.GaussianBlur(g, (3, 3), 0)

    def detect_sequence(self, frames: Iterable[Tuple[int, np.ndarray]],
                        progress: Optional[Callable[[int], None]] = None
                        ) -> Dict[int, List[Candidate]]:
        """Consume (idx, BGR frame) pairs in order; return candidates for every interior frame.

        The first and last frame get no candidates (three-frame differencing needs both
        neighbours)."""
        mog = cv2.createBackgroundSubtractorMOG2(history=60, varThreshold=25, detectShadows=False)
        buf: deque = deque(maxlen=3)
        out: Dict[int, List[Candidate]] = {}
        fg_prev = None
        n = 0
        for idx, frame in frames:
            g = self._prep(frame)
            fg = mog.apply(g)
            buf.append((idx, g, fg))
            n += 1
            if progress:
                progress(n)
            if len(buf) == 3:
                (_, g0, _), (i1, g1, fg1), (_, g2, _) = buf
                out[i1] = self._detect_middle(g0, g1, g2, fg1)
        return out

    def _detect_middle(self, g0, g1, g2, fg) -> List[Candidate]:
        p = self.params
        d1 = cv2.absdiff(g1, g0)
        d2 = cv2.absdiff(g2, g1)
        motion = np.minimum(d1, d2)
        _, binm = cv2.threshold(motion, p.diff_threshold, 255, cv2.THRESH_BINARY)
        if self._roi_mask is not None:
            binm = cv2.bitwise_and(binm, self._roi_mask)
        binm = cv2.dilate(binm, self._kernel, iterations=1)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(binm, connectivity=8)
        cands: List[Candidate] = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < p.min_area or area > self.max_area:
                continue
            fill = area / float(max(w * h, 1))
            if fill < p.min_fill:
                continue
            short, long_ = sorted((w, h))
            elong = long_ / float(max(short, 1))
            if elong > p.max_elongation:
                continue
            # crop with margin for contrast and strength measurements
            m = max(3, int(0.8 * max(w, h)))
            x0, y0 = max(x - m, 0), max(y - m, 0)
            x1, y1 = min(x + w + m, self.pw), min(y + h + m, self.ph)
            lab = labels[y0:y1, x0:x1] == i
            gray = g1[y0:y1, x0:x1]
            ring = ~cv2.dilate(lab.astype(np.uint8), self._kernel, iterations=2).astype(bool)
            if ring.sum() < 4:
                continue
            contrast = float(gray[lab].mean() - gray[ring].mean())
            strength = float(motion[y0:y1, x0:x1][lab].mean())
            fg_ratio = float((fg[y0:y1, x0:x1][lab] > 0).mean())
            score = (0.40 * min(strength / 80.0, 1.0)
                     + 0.25 * min(abs(contrast) / 60.0, 1.0)
                     + 0.20 * fg_ratio
                     + 0.15 * min(fill / 0.6, 1.0))
            if contrast > 0:        # white shuttle on darker background: mild preference
                score = min(1.0, score + 0.05)
            cx, cy = cents[i]
            cands.append(Candidate(float(cx / self.scale), float(cy / self.scale), float(area),
                                   float(min(score, 1.0)), contrast, float(elong)))
        cands.sort(key=lambda c: -c.score)
        return cands[:p.max_candidates]
