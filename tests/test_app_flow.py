"""Headless Streamlit end-to-end check of the main upload/analysis/corrections flow."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.synthetic import write_video

ROOT = Path(__file__).resolve().parents[1]


def _button(at: AppTest, text: str):
    matches = [b for b in at.button if text in b.label]
    assert matches, f"Button containing {text!r} not found"
    return matches[0]


def test_app_upload_analysis_corrections_and_compare(tmp_path):
    video = tmp_path / "smash.avi"
    write_video(video, n_frames=30, impact=10, fps=30)

    at = AppTest.from_file(ROOT / "app.py", default_timeout=120).run()
    assert not at.exception

    at.file_uploader[0].set_value(("smash.avi", video.read_bytes(), "video/x-msvideo")).run()
    assert not at.exception

    pose = next(c for c in at.checkbox if c.label == "Player pose analysis")
    pose.set_value(False).run()
    _button(at, "Run analysis").click().run()
    assert not at.exception
    assert at.success

    _button(at, "Use this impact frame").click().run()
    assert not at.exception
    _button(at, "Save current analysis as an attempt").click().run()
    assert not at.exception
    assert at.dataframe

    _button(at, "Save to outputs/").click().run()
    assert not at.exception
    assert any("Saved:" in str(s.value) for s in at.success)
