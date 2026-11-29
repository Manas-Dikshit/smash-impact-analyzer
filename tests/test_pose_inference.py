"""Smoke tests for pose loading/inference without downloading weights or PyTorch."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import models_config
from src.pipeline import AnalysisParams, run_analysis
from src.pose_analyzer import KP, ModelMissingError, PoseAnalyzer, PoseDetection
from tests.synthetic import write_video


class _Tensor:
    """Minimal stand-in for the Torch tensors in Ultralytics result objects."""

    def __init__(self, value):
        self._value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self._value

    def __len__(self):
        return len(self._value)


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy = _Tensor(xyxy)
        self.conf = _Tensor(conf)

    def __len__(self):
        return len(self.conf)


class _FakeYOLO:
    """Returns one pose on the first call and no detection on the second."""

    def __init__(self):
        self.path = None
        self.calls = 0

    def predict(self, frame, **kwargs):
        self.calls += 1
        if self.calls == 2:
            return [SimpleNamespace(boxes=_Boxes(np.empty((0, 4)), np.empty(0)), keypoints=None)]
        kxy = np.zeros((1, 17, 2), dtype=float)
        for name, xy in (("l_shoulder", (60, 100)), ("r_shoulder", (100, 100)),
                         ("l_elbow", (60, 150)), ("r_elbow", (100, 150)),
                         ("l_wrist", (60, 200)), ("r_wrist", (100, 200))):
            kxy[0, KP[name]] = xy
        return [SimpleNamespace(
            boxes=_Boxes(np.array([[40.0, 60.0, 200.0, 320.0]]), np.array([0.9])),
            keypoints=SimpleNamespace(xy=_Tensor(kxy), conf=_Tensor(np.ones((1, 17)))))]


def _patch_local_model(monkeypatch, yolo):
    import sys

    def factory(path):
        yolo.path = path
        return yolo

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=factory))
    monkeypatch.setattr(models_config, "validate_model_file", lambda *a, **k: (True, "ok"))


def test_pose_analyzer_loads_local_weights_and_detects(monkeypatch):
    fake = _FakeYOLO()
    _patch_local_model(monkeypatch, fake)

    analyzer = PoseAnalyzer(device="cpu")

    assert fake.path is not None and fake.path.endswith("yolov8n-pose.pt")
    det = analyzer.detect(np.zeros((320, 200, 3), np.uint8))
    assert isinstance(det, PoseDetection)
    assert det.kpts.shape == (17, 2) and det.conf.shape == (17,)
    assert det.box == (40.0, 60.0, 200.0, 320.0)
    assert det.score == pytest.approx(0.9)
    assert analyzer.detect(np.zeros((320, 200, 3), np.uint8)) is None


def test_pose_analyzer_requires_a_valid_local_model(monkeypatch):
    monkeypatch.setattr(models_config, "validate_model_file", lambda *a, **k: (False, "missing"))
    with pytest.raises(ModelMissingError):
        PoseAnalyzer(device="cpu")


class _StubPoseAnalyzer:
    """Feeds fixed keypoints through the real pipeline without loading YOLO."""

    def __init__(self):
        self.calls = 0

    def detect(self, frame_bgr, prev_center=None):
        self.calls += 1
        kpts = np.zeros((17, 2), dtype=float)
        conf = np.ones(17)
        for name, xy in (("l_shoulder", (60, 100)), ("r_shoulder", (100, 100)),
                         ("l_elbow", (60, 150)), ("r_elbow", (100, 150)),
                         ("l_wrist", (60, 200)), ("r_wrist", (100, 200)),
                         ("l_hip", (65, 200)), ("r_hip", (95, 200)), ("nose", (80, 60))):
            kpts[KP[name]] = xy
        return PoseDetection(kpts, conf, (50.0, 50.0, 150.0, 250.0), 0.9)


def test_pose_integration_feeds_pipeline_indicators(tmp_path):
    path = tmp_path / "pose.avi"
    write_video(path, n_frames=30, impact=10, fps=30)
    stub = _StubPoseAnalyzer()

    res = run_analysis(str(path), AnalysisParams(use_pose=True, pose_stride=2), pose_analyzer=stub)

    assert stub.calls == 15
    assert res.pose_df is not None and res.pose_df["pose_detected"].sum() == 15
    assert res.pose_summary["available"] is True
    assert res.pose_summary["hitting_arm"] in ("left", "right")
