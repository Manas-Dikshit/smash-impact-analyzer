"""Centralised model registry for Smash Impact Analyzer.

This file only *describes* models (source, license, path, checksum). Downloading
is implemented in ``download.py``; loading in ``src/pose_analyzer.py``.

Shuttlecock tracking is implemented with classical OpenCV motion analysis, so no
shuttlecock model is registered (and none is downloaded). ``models/shuttle/`` is
kept for users who later add a verified detector.
"""
from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
POSE_DIR = MODELS_DIR / "pose"
SHUTTLE_DIR = MODELS_DIR / "shuttle"
TMP_DIR = MODELS_DIR / ".tmp"

DEFAULT_POSE_MODEL_ID = "yolov8n_pose"


@dataclass(frozen=True)
class ModelSource:
    method: str                          # "http" | "huggingface"
    ref: str                             # direct URL, or Hugging Face repo id
    filename_in_repo: Optional[str] = None  # only for method == "huggingface"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    model_type: str                      # "pose" | "shuttle"
    filename: str
    local_dir: Path
    sources: Tuple[ModelSource, ...]     # tried in order
    version: str
    license: str
    license_url: str
    size_range_mb: Optional[Tuple[float, float]]  # sanity range, not an exact size
    sha256: Optional[str]                # None = upstream does not publish one
    required: bool
    description: str = ""

    @property
    def local_path(self) -> Path:
        return self.local_dir / self.filename


_ULTRALYTICS_ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.3.0"

MODELS: Dict[str, ModelSpec] = {
    "yolov8n_pose": ModelSpec(
        model_id="yolov8n_pose",
        name="YOLOv8n-Pose (nano)",
        model_type="pose",
        filename="yolov8n-pose.pt",
        local_dir=POSE_DIR,
        sources=(
            ModelSource("http", f"{_ULTRALYTICS_ASSETS}/yolov8n-pose.pt"),
            ModelSource("huggingface", "Ultralytics/YOLOv8", "yolov8n-pose.pt"),
        ),
        version="Ultralytics assets release v8.3.0",
        license="AGPL-3.0 (Ultralytics)",
        license_url="https://github.com/ultralytics/ultralytics/blob/main/LICENSE",
        size_range_mb=(4.0, 12.0),
        sha256=None,
        required=True,
        description="Lightweight 17-keypoint COCO pose model. Fine for academic / "
                    "portfolio use; AGPL-3.0 obligations apply if you distribute or "
                    "host a modified service.",
    ),
    "yolov8s_pose": ModelSpec(
        model_id="yolov8s_pose",
        name="YOLOv8s-Pose (small)",
        model_type="pose",
        filename="yolov8s-pose.pt",
        local_dir=POSE_DIR,
        sources=(
            ModelSource("http", f"{_ULTRALYTICS_ASSETS}/yolov8s-pose.pt"),
            ModelSource("huggingface", "Ultralytics/YOLOv8", "yolov8s-pose.pt"),
        ),
        version="Ultralytics assets release v8.3.0",
        license="AGPL-3.0 (Ultralytics)",
        license_url="https://github.com/ultralytics/ultralytics/blob/main/LICENSE",
        size_range_mb=(14.0, 40.0),
        sha256=None,
        required=False,
        description="Optional, more accurate pose model (slower on CPU). Download "
                    "with `python download.py --all`.",
    ),
}


def get_model(model_id: str) -> ModelSpec:
    return MODELS[model_id]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def validate_model_file(spec: ModelSpec, path: Optional[Path] = None,
                        check_sha: bool = False) -> Tuple[bool, str]:
    """Return (ok, reason). Checks existence, size range, container format, SHA256."""
    path = Path(path) if path else spec.local_path
    if not path.is_file():
        return False, "file does not exist"
    size = path.stat().st_size
    if size == 0:
        return False, "file is empty"
    if spec.size_range_mb:
        lo, hi = spec.size_range_mb
        mb = size / 1e6
        if not (lo <= mb <= hi):
            return False, f"size {mb:.1f} MB outside expected range {lo}-{hi} MB"
    if spec.filename.endswith(".pt") and not zipfile.is_zipfile(path):
        return False, "not a valid PyTorch checkpoint archive (truncated download?)"
    if check_sha and spec.sha256:
        actual = sha256_file(path)
        if actual.lower() != spec.sha256.lower():
            return False, f"SHA256 mismatch ({actual[:12]}… != {spec.sha256[:12]}…)"
    return True, "ok"


def model_status() -> Dict[str, Tuple[bool, str]]:
    return {mid: validate_model_file(spec) for mid, spec in MODELS.items()}
