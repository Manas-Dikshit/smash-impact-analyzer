# Smash Impact Analyzer

Local computer-vision tool that estimates badminton shuttlecock speed after a smash, traces its trajectory, finds the approximate impact frame, and analyses the player's pose. Every number comes from real video processing (OpenCV motion tracking + Kalman smoothing + least-squares physics).

<p>
  <a href="https://github.com/Manas-Dikshit/smash-impact-analyzer"><img alt="GitHub Repo" src="https://img.shields.io/badge/GitHub-smash--impact--analyzer-181717?logo=github&logoColor=white"></a>
  <a href="https://github.com/Manas-Dikshit/smash-impact-analyzer"><img alt="Open Repository" src="https://img.shields.io/badge/Open-Repository-2ea44f?logo=github"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-Arrays-013243?logo=numpy&logoColor=white">
  <img alt="SciPy" src="https://img.shields.io/badge/SciPy-Scientific-8CAAE6?logo=scipy&logoColor=white">
  <img alt="Pandas" src="https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white">
  <img alt="Plotly" src="https://img.shields.io/badge/Plotly-Charts-3F4F75?logo=plotly&logoColor=white">
  <img alt="Ultralytics YOLOv8" src="https://img.shields.io/badge/Ultralytics-YOLOv8--Pose-111111?logo=ultralytics&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-Runtime-EE4C2C?logo=pytorch&logoColor=white">
</p>

<p>
  <a href="https://skillicons.dev">
    <img src="https://skillicons.dev/icons?i=python,opencv,pytorch" alt="Tech stack icons" />
  </a>
</p>

**Quick links:** [Repository](https://github.com/Manas-Dikshit/smash-impact-analyzer) · [Report an issue](https://github.com/Manas-Dikshit/smash-impact-analyzer/issues) · [Models & license](#models) · [How it works](#how-it-works) · [Troubleshooting](TROUBLESHOOTING.md) · [Contributing](CONTRIBUTING.md)

## Screenshots

Computed from synthetic footage (not a real match):

![Annotated impact frame](assets/screenshot_annotated.png)

![Trajectory and speed](assets/screenshot_analysis.png)

## Architecture

```mermaid
flowchart LR
    U[Video upload / Streamlit UI] --> VP[Video Processor]
    VP --> SD[Shuttle Detector<br/>3-frame diff + MOG2 + contours]
    VP --> PA[Pose Analyzer<br/>YOLOv8-Pose]
    SD --> ST[Shuttle Tracker<br/>Kalman tracklets + DP chain]
    ST --> ID[Impact Detector]
    PA --> ID
    ST --> PE[Physics Engine<br/>least-squares speed + trajectory]
    ID --> PE
    PA --> PF[Performance Analyzer]
    PE --> PF
    PE --> VIZ[Visualizer + Report Generator]
    PF --> VIZ
    VIZ --> OUT[Annotated video / plots / CSV / JSON]
    CC[Court Calibration<br/>pixel to meter] -.-> PE
```

## How it works

- `shuttle_detector.py` finds motion candidates -> `shuttle_tracker.py` builds Kalman tracklets/chains with RTS smoothing and manual overrides.
- `impact_detector.py` estimates impact from trajectory direction/speed change (+ wrist proximity/motion when pose exists).
- `physics_engine.py` computes multi-frame least-squares speed (never a single noisy pair); m/s is reported only when calibrated.
- `performance_analyzer.py` produces a transparent experimental 0–100 index; marked "incomplete" when speed is unreliable.
- `pipeline.py` orchestrates the flow; `report_generator.py` exports CSV/JSON; `visualizer.py` renders overlays and Plotly charts.
- `app.py` provides the Streamlit UI for upload, calibration, review, correction, and export.

## Tech stack

| Area | Tools |
|---|---|
| App/UI | Streamlit, streamlit-image-coordinates |
| Computer vision | OpenCV, NumPy, SciPy |
| Pose estimation | Ultralytics YOLOv8-Pose, PyTorch |
| Analysis & charts | Pandas, Plotly, Matplotlib |
| Video/export | imageio-ffmpeg, FFmpeg-compatible MP4 output |
| Model download | requests, huggingface_hub |
| Tests | pytest |

## Project structure

```text
app.py                 # Streamlit UI
download.py            # one-time model downloader
models_config.py       # model registry/validation
src/
  pipeline.py          # end-to-end orchestration
  video_processor.py   # video metadata/frame reading
  shuttle_detector.py  # motion candidate detection
  shuttle_tracker.py   # Kalman tracklets + chaining
  impact_detector.py   # impact frame estimate
  physics_engine.py    # speed/trajectory math
  pose_analyzer.py     # YOLOv8 pose inference/features
  court_calibration.py # pixel-to-meter calibration
  performance_analyzer.py
  visualizer.py        # overlays/plots
  report_generator.py  # CSV/JSON export
tests/                 # automated pytest suite
assets/                # README screenshots
models/                # downloaded weights (local only)
outputs/               # generated reports/renders
```

## Install (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download.py          # one-time model download (needs internet)
streamlit run app.py        # works offline afterwards
python -m pytest -q tests
```

Optional GPU: install a CUDA build of PyTorch before `pip install -r requirements.txt`.

## Models

| Model | Source | License | Destination |
|---|---|---|---|
| YOLOv8n-Pose | [Ultralytics assets v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0) (HF fallback `Ultralytics/YOLOv8`) | AGPL-3.0 | `models/pose/` |
| YOLOv8s-Pose (optional, `--all`) | same | AGPL-3.0 | `models/pose/` |

No shuttlecock model is used: tracking is classical OpenCV (3-frame differencing, MOG2, contour filtering, Kalman tracklets + DP chaining). No SHA256 is published upstream, so files are checked by size range + archive validity. Weights load from local paths only; the app never downloads.

## Recording tips

Tripod, static camera, 120–240 fps, side-on view, good light, plain background, shuttle visible. For slow-motion exports set "Real capture FPS" in the sidebar.

## Calibration

- **Known length:** click 2 ends of a known distance.
- **Court corners:** click near-left, near-right, far-right, far-left corners (doubles 6.10 x 13.40 m or singles 5.18 m width). Once all four are placed, the preview draws the boundary, centre, and net lines.

## Limitations

Single camera = 2-D; airborne shuttle is not on the calibration plane so m/s is approximate; drag slows the shuttle fast so low fps misses initial speed (windowed speed underestimates the peak); impact detection is an estimate; pose angles are 2-D indicators; the performance index is not validated; no radar validation has been done; static camera assumed.

## Verification status

All 33 automated tests pass. They cover synthetic-video detection and tracking (~0.2 px mean error), exact impact-frame detection, manual impact/point overrides, speed/calibration/unit conversion and video metadata, missing/corrupted/unsupported videos and an invisible shuttle, CSV/JSON export, annotated MP4 rendering, and Plotly figure construction. The GitHub model download (6.8 MB) validates, a failed download does not overwrite a valid model, and the Hugging Face fallback is unit-tested with a stubbed client.

Also verified on Windows: real YOLOv8n-Pose inference with local weights (17 keypoints, score 0.897 on a sample person image), headless Streamlit startup, and a headless UI flow covering upload, analysis, impact correction, attempt saving, and report export.

**Still unverified**
- No real badminton footage was used. Moving players, lighting changes, and camera shake will need tuning.
- Calibration clicks need a manual browser check; headless AppTest cannot click the preview image.
- No radar or known-speed validation. Windowed speeds underestimate the true peak because drag slows the shuttle quickly after impact.
- No SHA256 checks: Ultralytics publishes none, so downloads use size range + archive validity.
- MediaPipe is future work, not implemented.

## Tuning for real footage

Use **Advanced tracking (real footage)** in the sidebar to raise the minimum blob area or lower the maximum elongation if players/court lines are detected, and to widen the association gate or allow more missed frames if the shuttle is lost. These map to `DetectorParams` in `src/shuttle_detector.py` and `TrackerParams` in `src/shuttle_tracker.py`; a tripod and a plain background still matter most.

## Documentation

- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — common setup/runtime issues and fixes.
- [CONTRIBUTING.md](CONTRIBUTING.md) — dev setup, tests, and PR notes.

## License

This project is licensed under the **GNU AGPL-3.0** — see [LICENSE](LICENSE).

AGPL is used because the default pose runtime depends on Ultralytics YOLOv8 (AGPL-3.0). If you distribute or host a modified version as a network service, review the AGPL obligations and [Ultralytics' license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).

## Future work

MediaPipe alternative, trained shuttle detector, camera-motion compensation, radar validation, 3-D.
