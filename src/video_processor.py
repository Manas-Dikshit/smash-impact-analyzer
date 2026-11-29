"""Video loading, metadata and frame/timestamp utilities (OpenCV)."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}


class VideoError(Exception):
    """Raised for missing, unsupported or corrupted video files."""


@dataclass
class VideoInfo:
    path: str
    fps: float                 # effective fps used for all timing
    container_fps: float       # what the file header reports
    frame_count: int
    width: int
    height: int
    duration_s: float
    fps_overridden: bool = False
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(path=self.path, fps=self.fps, container_fps=self.container_fps,
                    frame_count=self.frame_count, width=self.width, height=self.height,
                    duration_s=self.duration_s, fps_overridden=self.fps_overridden,
                    warnings=list(self.warnings))


def frame_timestamp(frame_idx: int, fps: float) -> float:
    """Timestamp (s) of a frame index: t = frame / fps."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    return frame_idx / fps


def frame_timestamps(frames, fps: float) -> np.ndarray:
    return np.asarray(list(frames), dtype=float) / fps


def time_to_frame(t_s: float, fps: float, frame_count: int) -> int:
    return int(min(max(round(t_s * fps), 0), max(frame_count - 1, 0)))


def open_video_info(path, fps_override: Optional[float] = None) -> VideoInfo:
    """Validate a video and return metadata. Raises VideoError with a friendly message."""
    p = Path(path)
    if not p.is_file():
        raise VideoError(f"File not found: {p}")
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise VideoError(f"Unsupported format '{p.suffix}'. Use one of: "
                         f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            raise VideoError("OpenCV could not open this file (unsupported codec or corrupted).")
        ok, first = cap.read()
        if not ok or first is None:
            raise VideoError("The video opened but no frame could be decoded (corrupted file?).")
        container_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        h, w = first.shape[:2]
    finally:
        cap.release()

    warnings: List[str] = []
    if frame_count <= 0:
        frame_count = _count_frames(p)   # some containers do not report a count
        if frame_count <= 0:
            raise VideoError("Could not determine the number of frames.")
    fps_valid = math.isfinite(container_fps) and 1.0 <= container_fps <= 1000.0
    overridden = bool(fps_override and fps_override > 0)
    if overridden:
        fps = float(fps_override)
        if fps_valid and abs(fps - container_fps) > 0.5:
            warnings.append(f"Using fps override {fps:g} (file header says {container_fps:g}). "
                            "Correct for slow-motion exports; a wrong value scales every speed.")
    elif fps_valid:
        fps = container_fps
    else:
        fps = 30.0
        warnings.append("File reports an invalid frame rate; assuming 30 fps. "
                        "Set the real frame rate in the sidebar.")
    if fps < 50:
        warnings.append(f"Low frame rate ({fps:g} fps): a fast smash can move hundreds of pixels "
                        "per frame and the first post-impact positions may be missed. "
                        "Record at 120-240 fps if possible.")
    if min(w, h) < 480:
        warnings.append("Low resolution: the shuttlecock may be only a few pixels wide.")
    return VideoInfo(str(p), fps, container_fps, frame_count, w, h, frame_count / fps,
                     overridden, warnings)


def _count_frames(p: Path) -> int:
    cap = cv2.VideoCapture(str(p))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def iter_frames(path, start: int = 0, end: Optional[int] = None,
                stride: int = 1) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame) for start <= idx <= end. Stops quietly at read failure."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError("Could not reopen video for reading.")
    try:
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        idx = start
        while end is None or idx <= end:
            ok, frame = cap.read()
            if not ok:
                break
            if (idx - start) % stride == 0:
                yield idx, frame
            idx += 1
    finally:
        cap.release()


def read_frame(path, idx: int) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def save_upload(data: bytes, filename: str, directory) -> Path:
    """Store uploaded bytes under a content-hash name (identical uploads reuse the file)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(data).hexdigest()[:12]
    suffix = Path(filename).suffix.lower() or ".mp4"
    out = directory / f"{digest}{suffix}"
    if not out.exists():
        out.write_bytes(data)
    return out


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
