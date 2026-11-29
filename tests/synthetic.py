"""Synthetic test footage with exactly known ground truth (used by the tests only)."""
from __future__ import annotations

import cv2
import numpy as np


def shuttle_positions(n_frames=90, impact=40, fps=60):
    """Ground-truth shuttle centre per frame: slow descent -> hit -> fast decelerating flight."""
    pos = {}
    x, y = 200.0, 120.0
    vx, vy = 6.0, 3.0              # px/frame before the hit
    for f in range(n_frames):
        if f == impact:
            vx, vy = 38.0, 20.0     # post-hit velocity (px/frame)
        elif f > impact:
            vx *= 0.93; vy = vy * 0.93 + 0.6   # drag + gravity-ish
        x += vx; y += vy
        pos[f] = (x, y)
    return pos


def write_video(path, n_frames=90, impact=40, fps=60, size=(960, 540), seed=0,
                shuttle_visible=None, fourcc="MJPG"):
    rng = np.random.default_rng(seed)
    w, h = size
    bg = np.full((h, w, 3), 70, np.uint8)
    cv2.line(bg, (0, int(h * 0.8)), (w, int(h * 0.8)), (120, 120, 120), 3)
    cv2.rectangle(bg, (50, 50), (w - 50, h - 50), (95, 95, 95), 2)
    truth = shuttle_positions(n_frames, impact, fps)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError("cannot open VideoWriter")
    for f in range(n_frames):
        img = bg.copy()
        # slow "player" distractor (large moving blob)
        px = int(700 + 40 * np.sin(f / 15))
        cv2.ellipse(img, (px, 330), (40, 110), 0, 0, 360, (40, 40, 160), -1)
        # flickering sensor noise
        img = np.clip(img.astype(np.int16) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
        if shuttle_visible is None or shuttle_visible(f):
            x, y = truth[f]
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(img, (int(round(x)), int(round(y))), 5, (245, 245, 245), -1)
        vw.write(img)
    vw.release()
    return truth
