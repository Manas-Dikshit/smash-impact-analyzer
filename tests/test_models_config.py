import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import download
import models_config as mc


def test_registry_is_consistent():
    assert mc.DEFAULT_POSE_MODEL_ID in mc.MODELS
    for spec in mc.MODELS.values():
        assert spec.sources and spec.license and spec.filename
        assert spec.local_path.parent == spec.local_dir
    assert any(s.required for s in mc.MODELS.values())


def test_validation_rejects_missing_empty_truncated_and_wrong_checksum(tmp_path):
    spec = mc.MODELS["yolov8n_pose"]
    ok, _ = mc.validate_model_file(spec, tmp_path / "nope.pt"); assert not ok
    empty = tmp_path / "e.pt"; empty.write_bytes(b""); assert not mc.validate_model_file(spec, empty)[0]
    junk = tmp_path / "j.pt"; junk.write_bytes(b"x" * 6_000_000)       # right size, not an archive
    ok, why = mc.validate_model_file(spec, junk); assert not ok and "archive" in why
    good = tmp_path / "g.pt"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("data.pkl", b"\0" * 6_000_000)
    assert mc.validate_model_file(spec, good)[0]
    from dataclasses import replace
    wrong = replace(spec, sha256="0" * 64)
    ok, why = mc.validate_model_file(wrong, good, check_sha=True); assert not ok and "SHA256" in why


def test_failed_download_never_overwrites_valid_model(tmp_path, monkeypatch):
    from dataclasses import replace
    spec = replace(mc.MODELS["yolov8n_pose"], local_dir=tmp_path / "m",
                   sources=(mc.ModelSource("http", "http://127.0.0.1:9/none.pt"),))
    spec.local_dir.mkdir()
    with zipfile.ZipFile(spec.local_path, "w") as z:
        z.writestr("d", b"\0" * 6_000_000)
    before = spec.local_path.read_bytes()
    monkeypatch.setattr(download, "TMP_DIR", tmp_path / "tmp")
    # forced re-download from an unreachable source must fail and leave the file intact
    assert download.process_model(spec, force=True, retries=1) == "failed"
    assert spec.local_path.read_bytes() == before
    assert not list((tmp_path / "tmp").glob("*.part"))
    # valid existing file is skipped without any network access
    assert download.process_model(spec, force=False, retries=1) == "skipped"


def test_huggingface_fallback_moves_valid_file_and_cleans_temp(tmp_path, monkeypatch):
    import sys
    from dataclasses import replace

    spec = replace(mc.MODELS["yolov8n_pose"], local_dir=tmp_path / "m",
                   sources=(mc.ModelSource("huggingface", "org/repo", "yolov8n-pose.pt"),))
    spec.local_dir.mkdir()
    tmp_dir = tmp_path / "tmp"
    monkeypatch.setattr(download, "TMP_DIR", tmp_dir)

    def fake_download(repo_id, filename, local_dir):
        got = Path(local_dir) / filename
        got.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(got, "w") as z:
            z.writestr("data.pkl", b"\0" * 6_000_000)
        return str(got)

    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        SimpleNamespace(hf_hub_download=fake_download))

    assert download.process_model(spec, force=False, retries=1) == "downloaded"
    assert mc.validate_model_file(spec)[0]
    assert not (tmp_dir / "hf").exists()
