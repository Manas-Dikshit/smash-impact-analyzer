"""Temporal tracking of shuttlecock candidates.

Stages
  1. Tracklet building: constant-velocity Kalman prediction + gated nearest-candidate
     association (a tracklet is a short, kinematically consistent chain).
  2. Chaining: a racket hit reverses/accelerates the shuttle so a single constant-velocity
     tracklet cannot follow it. Tracklets are therefore joined by dynamic programming
     over (time gap, plausible distance) and the highest-scoring chain is kept.
  3. Smoothing: an RTS (Kalman) smoother produces the displayed trajectory. Speeds are NOT
     computed from the smoothed positions (smoothing blurs the velocity discontinuity at
     impact) but from the raw measurements.
  4. Manual correction: user-marked points override automatic ones (status 'manual').
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .shuttle_detector import Candidate


# ------------------------------------------------------------- Kalman
class CVKalman:
    """2-D constant-velocity Kalman filter, time step in frames. State [x, y, vx, vy]."""

    def __init__(self, x: float, y: float, meas_sigma: float, accel_sigma: float,
                 vel_sigma0: float):
        self.x = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([meas_sigma ** 2, meas_sigma ** 2, vel_sigma0 ** 2, vel_sigma0 ** 2])
        self.q = accel_sigma ** 2
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    @staticmethod
    def _F(dt: float) -> np.ndarray:
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        return F

    def _Q(self, dt: float) -> np.ndarray:
        a, b, c = dt ** 4 / 4, dt ** 3 / 2, dt ** 2
        return self.q * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])

    def predict(self, dt: float = 1.0):
        F = self._F(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self._Q(dt)
        return F

    def update(self, z: Sequence[float], sigma: float):
        R = np.eye(2) * sigma ** 2
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, float) - self.H @ self.x)
        self.P = (np.eye(4) - K @ self.H) @ self.P

    @property
    def speed(self) -> float:
        return float(np.hypot(self.x[2], self.x[3]))

    @property
    def pos_sigma(self) -> float:
        return float(np.sqrt(max(self.P[0, 0], self.P[1, 1])))


def rts_smooth(frames: Sequence[int], meas: Dict[int, Tuple[float, float, float]],
               accel_sigma: float, vel_sigma0: float) -> Dict[int, Tuple[float, float]]:
    """Rauch-Tung-Striebel smoother over consecutive ``frames``.

    meas: frame -> (x, y, sigma). Frames without a measurement are predicted/bridged."""
    frames = list(frames)
    first = next(f for f in frames if f in meas)
    x0, y0, s0 = meas[first]
    kf = CVKalman(x0, y0, s0, accel_sigma, vel_sigma0)
    xs_f, Ps_f, xs_p, Ps_p, Fs = [], [], [], [], []
    started = False
    for f in frames:
        if f < first:
            continue
        if started:
            F = kf.predict(1.0)
        else:
            F = np.eye(4)
            started = True
        xs_p.append(kf.x.copy()); Ps_p.append(kf.P.copy()); Fs.append(F)
        if f in meas:
            kf.update(meas[f][:2], meas[f][2])
        xs_f.append(kf.x.copy()); Ps_f.append(kf.P.copy())
    n = len(xs_f)
    xs_s = [None] * n
    xs_s[-1] = xs_f[-1]
    P_s = Ps_f[-1]
    for k in range(n - 2, -1, -1):
        F = Fs[k + 1]
        C = Ps_f[k] @ F.T @ np.linalg.inv(Ps_p[k + 1])
        xs_s[k] = xs_f[k] + C @ (xs_s[k + 1] - xs_p[k + 1])
    used = [f for f in frames if f >= first]
    return {f: (float(s[0]), float(s[1])) for f, s in zip(used, xs_s)}


# ------------------------------------------------------------- tracklets
@dataclass
class TrackerParams:
    frame_width: int = 1280
    min_len: int = 3                 # minimum detections in a tracklet
    max_gap: int = 3                 # consecutive missed frames tolerated inside a tracklet
    chain_gap_frames: int = 8        # max gap when chaining tracklets (e.g. across impact)
    gate_base_frac: float = 0.03     # gate = base + rel*speed + 1.5*sigma (capped)
    gate_rel: float = 0.6
    max_step_frac: float = 0.35      # max plausible displacement per frame, fraction of width
    meas_sigma: float = 2.0          # px
    accel_frac: float = 0.02         # process-noise acceleration, fraction of width / frame^2
    manual_sigma: float = 0.5

    @property
    def gate_base(self): return self.gate_base_frac * self.frame_width
    @property
    def max_step(self): return self.max_step_frac * self.frame_width
    @property
    def accel_sigma(self): return self.accel_frac * self.frame_width


@dataclass
class Tracklet:
    points: List[Tuple[int, float, float, float]]   # (frame, x, y, score)
    keys: List[Tuple[int, int]]                       # (frame, candidate index)

    @property
    def start(self): return self.points[0][0]
    @property
    def end(self): return self.points[-1][0]
    @property
    def path_length(self):
        p = np.array([(x, y) for _, x, y, _ in self.points])
        return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0

    def score(self, width: int) -> float:
        # long, confident, *moving* chains win; static false positives are damped
        move = float(np.clip(self.path_length / (0.08 * width), 0.05, 1.0))
        return float(sum(p[3] for p in self.points) * move)


def build_tracklets(cands: Dict[int, List[Candidate]], params: TrackerParams) -> List[Tracklet]:
    frames = sorted(cands)
    if not frames:
        return []
    last = frames[-1]
    used: Set[Tuple[int, int]] = set()
    result: List[Tracklet] = []
    for f0 in frames:
        for ci0, c0 in enumerate(cands[f0]):
            if (f0, ci0) in used:
                continue
            kf = CVKalman(c0.x, c0.y, params.meas_sigma, params.accel_sigma,
                          vel_sigma0=0.1 * params.frame_width)
            pts = [(f0, c0.x, c0.y, c0.score)]
            keys = [(f0, ci0)]
            misses = 0
            for g in range(f0 + 1, last + 1):
                kf.predict(1.0)
                gate = min(params.max_step,
                           params.gate_base + params.gate_rel * kf.speed + 1.5 * kf.pos_sigma * 0.2)
                best, best_cost = None, None
                for ci, c in enumerate(cands.get(g, [])):
                    if (g, ci) in used:
                        continue
                    d = float(np.hypot(c.x - kf.x[0], c.y - kf.x[1]))
                    if d > gate:
                        continue
                    cost = d / gate + 0.5 * (1.0 - c.score)
                    if best_cost is None or cost < best_cost:
                        best, best_cost = ci, cost
                if best is None:
                    misses += 1
                    if misses > params.max_gap:
                        break
                    continue
                c = cands[g][best]
                kf.update((c.x, c.y), params.meas_sigma)
                pts.append((g, c.x, c.y, c.score))
                keys.append((g, best))
                misses = 0
            if len(pts) >= params.min_len:
                used.update(keys)
                result.append(Tracklet(pts, keys))
    return result


def chain_tracklets(tracklets: List[Tracklet], params: TrackerParams,
                    max_tracklets: int = 250) -> List[Tuple[int, float, float, float]]:
    """Best-scoring chain (dynamic programming over a DAG ordered by start time)."""
    if not tracklets:
        return []
    tl = sorted(tracklets, key=lambda t: -t.score(params.frame_width))[:max_tracklets]
    tl.sort(key=lambda t: t.start)
    n = len(tl)
    sc = [t.score(params.frame_width) for t in tl]
    best = list(sc)
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            gap = tl[i].start - tl[j].end
            if gap < 1 or gap > params.chain_gap_frames:
                continue
            a, b = tl[j].points[-1], tl[i].points[0]
            dist = float(np.hypot(b[1] - a[1], b[2] - a[2]))
            if dist > params.max_step * gap:
                continue
            if best[j] + sc[i] > best[i]:
                best[i], prev[i] = best[j] + sc[i], j
    k = int(np.argmax(best))
    chain = []
    while k != -1:
        chain.append(k)
        k = prev[k]
    pts: List[Tuple[int, float, float, float]] = []
    for k in reversed(chain):
        pts.extend(tl[k].points)
    return pts


def auto_track(cands: Dict[int, List[Candidate]], params: TrackerParams
               ) -> List[Tuple[int, float, float, float]]:
    """Automatic measurements: list of (frame, x, y, confidence)."""
    return chain_tracklets(build_tracklets(cands, params), params)


# ------------------------------------------------------------- finalize
def finalize_track(frames: Sequence[int], fps: float,
                   auto_points: Sequence[Tuple[int, float, float, float]],
                   params: TrackerParams,
                   manual: Optional[Dict[int, Tuple[float, float]]] = None,
                   rejected: Optional[Iterable[int]] = None,
                   use_auto: bool = True) -> pd.DataFrame:
    """Merge automatic + manual measurements into a per-frame table with smoothing.

    Columns: frame, time_s, x_raw, y_raw, x, y, confidence, status, source
      status: detected | manual | interpolated | not_tracked
    """
    manual = manual or {}
    rejected = set(rejected or [])
    frames = list(frames)
    fset = set(frames)
    meas: Dict[int, Tuple[float, float, float, float, str]] = {}
    if use_auto:
        for f, x, y, conf in auto_points:
            if f in fset and f not in rejected:
                meas[f] = (x, y, max(0.05, min(float(conf), 1.0)), params.meas_sigma
                           * (1.0 + 2.0 * (1.0 - min(conf, 1.0))), "auto")
    for f, (x, y) in manual.items():
        if f in fset:
            meas[f] = (float(x), float(y), 1.0, params.manual_sigma, "manual")

    df = pd.DataFrame({"frame": frames, "time_s": np.asarray(frames, float) / fps})
    for c in ("x_raw", "y_raw", "x", "y"):
        df[c] = np.nan
    df["confidence"] = 0.0
    df["status"] = "not_tracked"
    df["source"] = ""
    if len(meas) == 0:
        return df

    mf = sorted(meas)
    rng = [f for f in frames if mf[0] <= f <= mf[-1]]
    smooth = rts_smooth(rng, {f: (m[0], m[1], m[3]) for f, m in meas.items()},
                        params.accel_sigma, 0.1 * params.frame_width)
    idx = {f: i for i, f in enumerate(frames)}
    for f in rng:
        i = idx[f]
        sx, sy = smooth[f]
        df.at[i, "x"], df.at[i, "y"] = sx, sy
        if f in meas:
            x, y, conf, _, src = meas[f]
            df.at[i, "x_raw"], df.at[i, "y_raw"] = x, y
            df.at[i, "confidence"] = conf
            df.at[i, "status"] = "manual" if src == "manual" else "detected"
            df.at[i, "source"] = src
        else:
            df.at[i, "confidence"] = 0.2
            df.at[i, "status"] = "interpolated"
            df.at[i, "source"] = "kalman"
    return df


def tracking_confidence(df: pd.DataFrame) -> float:
    """Mean per-frame confidence over the tracked range (gaps count as low confidence)."""
    tr = df[df["status"] != "not_tracked"]
    return float(tr["confidence"].mean()) if len(tr) else 0.0


def detection_ratio(df: pd.DataFrame) -> float:
    tr = df[df["status"] != "not_tracked"]
    return float(tr["status"].isin(["detected", "manual"]).mean()) if len(tr) else 0.0


def measured_points(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Frames and raw (x, y) for detected/manual points."""
    m = df[df["status"].isin(["detected", "manual"])]
    return m["frame"].to_numpy(int), m[["x_raw", "y_raw"]].to_numpy(float)
