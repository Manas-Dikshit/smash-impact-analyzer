# Troubleshooting

## `Pose model not available` / pose skipped

Run the one-time model download (needs internet):

```powershell
python download.py
```

This places weights in `models/pose/`. The app loads models from local paths only and does not download at runtime.

## Model download fails

- Check your internet connection and retry `python download.py`.
- The downloader tries the Ultralytics GitHub release first, then a Hugging Face fallback.
- A failed download does not overwrite an existing valid model.
- No SHA256 is published upstream; downloads are validated by size range and archive validity.

## `ffmpeg` / annotated video export issues

The project uses `imageio-ffmpeg` for a bundled ffmpeg. If export fails:

```powershell
pip install -r requirements.txt
```

If you have a system ffmpeg installed, make sure it is on `PATH` and retry.

## Streamlit won't start / dependency errors

Use a clean virtual environment with Python 3.10+:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Windows asyncio `ConnectionResetError` on shutdown

A traceback like:

```text
Exception in callback _ProactorBasePipeTransport._call_connection_lost()
...
ConnectionResetError: [WinError 10054] An existing connection was forcibly closed by the remote host
```

usually comes from Python/Streamlit's Windows asyncio transport when the browser tab disconnects or the server is stopped (`Ctrl+C`). It is generally harmless if the app worked normally. If it happens mid-run, update Streamlit and rerun with the exact command/context that triggers it.

## Tracking looks wrong on real footage

- Use a tripod/static camera, plain background, good light, and side-on view (120–240 fps is best).
- For phone slow-motion exports, set **Real capture FPS** in the sidebar.
- Use **Advanced tracking (real footage)** to tune min blob area, max elongation, association gate, and max missed frames.
- Add manual shuttle points / correct impact frame in the UI when needed.

## Speeds look too low

- Low FPS misses the fastest post-impact frames; drag slows the shuttle quickly.
- Windowed speed underestimates the true peak.
- m/s is only shown when calibration is set; without calibration speed is reported in px/s.
- Single-camera 2D tracking and off-plane motion make m/s approximate.
