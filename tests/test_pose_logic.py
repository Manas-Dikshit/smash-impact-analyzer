import numpy as np
from src.pose_analyzer import PoseDetection, pose_features, summarize_pose, KP


def _pose(wrist_xy):
    k = np.zeros((17, 2)); c = np.ones(17)
    k[KP["r_shoulder"]] = (100, 100); k[KP["l_shoulder"]] = (60, 100)
    k[KP["r_elbow"]] = (100, 150); k[KP["r_wrist"]] = wrist_xy
    k[KP["r_hip"]] = (95, 200); k[KP["l_hip"]] = (65, 200)
    k[KP["nose"]] = (80, 60); k[KP["r_ankle"]] = (95, 300); k[KP["l_ankle"]] = (65, 300)
    return PoseDetection(k, c, (0, 0, 200, 320), 0.9)


def test_straight_arm_has_extension_one_and_angle_180():
    poses = {f: _pose((100, 200)) for f in range(10)}
    df = pose_features(poses, list(range(10)), 30.0)
    assert np.allclose(df["r_extension"].dropna(), 1.0)
    assert np.allclose(df["r_elbow_angle"].dropna(), 180.0, atol=1e-6)


def test_bent_arm_lower_extension_and_summary():
    poses = {f: _pose((140, 150)) for f in range(10)}
    df = pose_features(poses, list(range(10)), 30.0)
    s = summarize_pose(df, 5, 30.0, 1.75)
    assert s["available"] and s["extension_at_impact"] < 0.9
