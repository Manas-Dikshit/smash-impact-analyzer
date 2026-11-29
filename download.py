#!/usr/bin/env python
"""Download pretrained models listed in ``models_config.py``.

Usage:
    python download.py             # required models only
    python download.py --all       # also optional models
    python download.py --only yolov8n_pose --force
    python download.py --list      # show registry (source, license, size, checksum)

Behaviour: skips valid existing files, downloads to ``models/.tmp`` first, validates,
then atomically moves into place. A valid model is never overwritten by a failed or
incomplete download. Exit code 1 if any *required* model could not be obtained.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

from models_config import (MODELS, TMP_DIR, ModelSource, ModelSpec,
                           validate_model_file)


class DownloadError(RuntimeError):
    pass


_last_pct = [-1]


def _progress(done: int, total: int, label: str) -> None:
    if total > 0:
        if int(100 * done / total) == _last_pct[0] and done != total:
            return  # redraw only when the integer percentage changes
        _last_pct[0] = int(100 * done / total)
        pct = 100 * done / total
        bar = "#" * int(pct // 4)
        sys.stdout.write(f"\r  {label}: [{bar:<25}] {pct:5.1f}%  {done/1e6:6.1f}/{total/1e6:.1f} MB")
    else:
        sys.stdout.write(f"\r  {label}: {done/1e6:.1f} MB")
    sys.stdout.flush()


def _fetch_http(url: str, dest: Path, label: str, timeout: int = 30) -> None:
    try:
        import requests
    except ImportError:  # standard-library fallback
        import urllib.request
        with urllib.request.urlopen(url, timeout=timeout) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                _progress(done, total, label)
        print()
        return
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    _progress(done, total, label)
    print()
    if total and done != total:
        raise DownloadError(f"incomplete download ({done} of {total} bytes)")


def _fetch_hf(src: ModelSource, dest: Path) -> None:
    from huggingface_hub import hf_hub_download
    hf_dir = TMP_DIR / "hf"
    try:
        got = hf_hub_download(repo_id=src.ref, filename=src.filename_in_repo,
                              local_dir=str(hf_dir))
        shutil.move(got, dest)
    finally:
        shutil.rmtree(hf_dir, ignore_errors=True)


def _cleanup_tmp(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def process_model(spec: ModelSpec, force: bool, retries: int) -> str:
    """Return 'downloaded' | 'skipped' | 'failed'."""
    spec.local_dir.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    final = spec.local_path

    if final.exists() and not force:
        ok, why = validate_model_file(spec, check_sha=True)
        if ok:
            print(f"[skip]  {spec.name}: valid file already at {final}")
            return "skipped"
        print(f"[warn]  {spec.name}: existing file invalid ({why}); will re-download "
              f"(old file kept until a valid replacement arrives)")

    tmp = TMP_DIR / (spec.filename + ".part")
    for src in spec.sources:
        where = src.ref if src.method == "http" else f"hf://{src.ref}/{src.filename_in_repo}"
        for attempt in range(1, retries + 1):
            print(f"[get]   {spec.name} <- {where} (attempt {attempt}/{retries})")
            _cleanup_tmp(tmp)
            try:
                if src.method == "http":
                    _fetch_http(src.ref, tmp, spec.filename)
                elif src.method == "huggingface":
                    _fetch_hf(src, tmp)
                else:
                    raise DownloadError(f"unknown method {src.method}")
                ok, why = validate_model_file(spec, path=tmp, check_sha=True)
                if not ok:
                    raise DownloadError(f"validation failed: {why}")
                os.replace(tmp, final)          # atomic move; only valid files get here
                print(f"[ok]    {spec.name} saved to {final} "
                      f"({final.stat().st_size/1e6:.1f} MB, validated)")
                return "downloaded"
            except Exception as exc:  # noqa: BLE001 - report and retry
                print(f"\n[error] {type(exc).__name__}: {exc}")
                _cleanup_tmp(tmp)
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 8))
    return "failed"


def print_registry() -> None:
    for spec in MODELS.values():
        print(f"\n{spec.model_id}  ({'required' if spec.required else 'optional'})")
        print(f"  name     : {spec.name}")
        print(f"  type     : {spec.model_type}")
        print(f"  version  : {spec.version}")
        print(f"  license  : {spec.license}  {spec.license_url}")
        print(f"  dest     : {spec.local_path}")
        print(f"  size     : ~{spec.size_range_mb[0]}-{spec.size_range_mb[1]} MB (sanity range)"
              if spec.size_range_mb else "  size     : unknown")
        print(f"  sha256   : {spec.sha256 or 'not published by upstream - size + archive check only'}")
        for s in spec.sources:
            print(f"  source   : {s.method}: {s.ref} {s.filename_in_repo or ''}")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download pretrained models.")
    ap.add_argument("--all", action="store_true", help="also download optional models")
    ap.add_argument("--only", nargs="*", help="model ids to download")
    ap.add_argument("--force", action="store_true", help="re-download even if valid")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--list", action="store_true", help="print the model registry and exit")
    args = ap.parse_args(argv)

    if args.list:
        print_registry()
        return 0

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    for stale in TMP_DIR.glob("*.part"):      # leftovers from interrupted runs
        _cleanup_tmp(stale)

    if args.only:
        unknown = [m for m in args.only if m not in MODELS]
        if unknown:
            print(f"Unknown model id(s): {unknown}. Known: {list(MODELS)}")
            return 2
        specs = [MODELS[m] for m in args.only]
    else:
        specs = [s for s in MODELS.values() if s.required or args.all]

    results: List[Tuple[ModelSpec, str]] = [(s, process_model(s, args.force, args.retries))
                                            for s in specs]
    shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("\n=== Summary ===")
    for spec, status in results:
        print(f"  {status:<10} {spec.model_id:<14} {'(required)' if spec.required else '(optional)'}")
    failed_required = [s for s, st in results if st == "failed" and s.required]
    if failed_required:
        print("\nRequired model download FAILED. Check your internet connection and rerun "
              "`python download.py`.")
        return 1
    print("\nAll required models are present and validated. The app now works offline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
