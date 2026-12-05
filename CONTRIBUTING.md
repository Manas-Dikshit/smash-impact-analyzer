# Contributing

Small project, small changes. Please keep PRs focused.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download.py
```

## Run

```powershell
streamlit run app.py
```

## Tests

Run the automated tests before opening a PR:

```powershell
python -m pytest -q tests
```

Notes:
- Tests use synthetic/generated data; no real badminton footage is required.
- Pose inference tests expect the YOLOv8 pose weights to be available locally (`python download.py`).
- If you change tracking/calibration/speed logic, add or update a test in `tests/`.

## Reporting issues

When reporting a bug, include:
- OS and Python version
- the command you ran
- the full error/traceback
- whether a pose model is present in `models/pose/`
- video details if relevant (fps, resolution, phone slow-mo/exported), but do not share private footage unless needed

## Scope

Good contributions: bug fixes, tracking/calibration accuracy improvements, tests, docs, and real-footage tuning notes.

Please avoid adding new dependencies unless they are clearly necessary.
