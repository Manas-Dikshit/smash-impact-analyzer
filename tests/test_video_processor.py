import numpy as np
import pytest

from src.video_processor import (VideoError, frame_timestamp, frame_timestamps, iter_frames,
                                 open_video_info, save_upload, time_to_frame)
from tests.synthetic import write_video


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "clip.avi"
    write_video(p, n_frames=30, impact=10, fps=60)
    return p


def test_timestamps():
    assert frame_timestamp(30, 60) == pytest.approx(0.5)
    assert frame_timestamp(0, 30) == 0
    assert np.allclose(frame_timestamps([0, 1, 2], 30), [0, 1 / 30, 2 / 30])
    assert time_to_frame(0.5, 60, 100) == 30
    assert time_to_frame(99, 60, 100) == 99            # clamped
    with pytest.raises(ValueError):
        frame_timestamp(1, 0)


def test_metadata(video):
    info = open_video_info(video)
    assert (info.width, info.height, info.frame_count) == (960, 540, 30)
    assert info.fps == pytest.approx(60.0)
    assert info.duration_s == pytest.approx(0.5)
    assert any("Low frame rate" in w for w in info.warnings) is False   # 60 fps is fine


def test_fps_override_for_slow_motion_exports(video):
    info = open_video_info(video, fps_override=240)
    assert info.fps == 240 and info.fps_overridden
    assert info.duration_s == pytest.approx(30 / 240)
    assert any("override" in w for w in info.warnings)


def test_iter_frames_range(video):
    idx = [i for i, _ in iter_frames(video, 5, 9)]
    assert idx == [5, 6, 7, 8, 9]


def test_invalid_inputs(tmp_path):
    with pytest.raises(VideoError):
        open_video_info(tmp_path / "missing.mp4")
    bad_ext = tmp_path / "x.txt"; bad_ext.write_text("hi")
    with pytest.raises(VideoError, match="Unsupported"):
        open_video_info(bad_ext)
    corrupt = tmp_path / "broken.mp4"; corrupt.write_bytes(np.random.bytes(4096))
    with pytest.raises(VideoError):
        open_video_info(corrupt)


def test_save_upload_dedupes(tmp_path):
    a = save_upload(b"abc", "a.MP4", tmp_path)
    b = save_upload(b"abc", "other.mp4", tmp_path)
    assert a == b and a.suffix == ".mp4"
