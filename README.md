# Smash Impact Analyzer
Local computer-vision tool that estimates badminton shuttlecock speed after a smash, traces its
trajectory, finds the approximate impact frame and analyses the player's pose. Every number comes
from real video processing (OpenCV motion tracking + Kalman smoothing + least-squares physics).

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
| Model | Source | License | Dest |
|---|---|---|---|
| YOLOv8n-Pose | github.com/ultralytics/assets release v8.3.0 (HF fallback `Ultralytics/YOLOv8`) | AGPL-3.0 | `models/pose/` |
| YOLOv8s-Pose (optional, `--all`) | same | AGPL-3.0 | `models/pose/` |
No shuttlecock model is used: tracking is classical OpenCV (3-frame differencing, MOG2, contour filtering,
Kalman tracklets + DP chaining). No SHA256 is published upstream, so files are checked by size range + archive validity.
Weights load from local paths only; the app never downloads.

## How it works
- `shuttle_detector.py` candidates -> `shuttle_tracker.py` tracklets/chain/RTS smoothing, manual overrides.
- `impact_detector.py` trajectory direction/speed change (+ wrist proximity/motion when pose exists).
- `physics_engine.py` multi-frame least-squares speed, never a single noisy pair; m/s only when calibrated.
- `performance_analyzer.py` transparent experimental 0-100 index; "incomplete" if speed unreliable.
- `pipeline.py` orchestration; `report_generator.py` CSV/JSON; `visualizer.py` overlays/Plotly.

## Recording tips
Tripod, static camera, 120-240 fps, side-on view, good light, plain background, shuttle visible.
For slow-motion exports set "Real capture FPS" in the sidebar.

## Calibration
"Known length": click 2 ends of a known distance. "Court corners": click near-left, near-right,
far-right, far-left corners (doubles 6.10 x 13.40 m or singles 5.18 m width).

## Limitations
Single camera = 2-D; airborne shuttle is not on the calibration plane so m/s is approximate; drag slows
the shuttle fast so low fps misses initial speed (windowed speed underestimates the peak); impact
detection is an estimate; pose angles are 2-D indicators; the index is not validated; no radar
validation has been done; static camera assumed.

## Future work
MediaPipe alternative, trained shuttle detector, camera-motion compensation, radar validation, 3-D.
