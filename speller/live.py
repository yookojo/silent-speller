"""Live gesture detector: trained logistic regression applied to the AirPods motion stream.

Train (from recorded sessions) and save:
    .venv/bin/python -m speller.live train --gesture clench
Model file: data/models/<gesture>_lr.json  (weights, standardization, held-out m and f,
and out-of-fold detector outputs for the simulator's empirical noise).
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from speller.detector import LogisticRegression, PlattScaler, cross_val_proba, stratified_folds
from speller.features import feature_names, features, session_dataset

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ROOT / "data" / "models"          # bundled demo detector (trained on the author)
USER = ROOT / "data" / "me"                 # your own recordings and detector (git-ignored)
USER_SESSIONS, USER_MODELS = USER / "sessions", USER / "models"


def sessions_for(gesture: str, root: pathlib.Path | None = None) -> list[pathlib.Path]:
    root = root or ROOT / "data" / "sessions"
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(gesture + "-"))


def model_path(gesture: str = "clench") -> tuple[pathlib.Path, bool]:
    """(path, personal): your own detector if you have trained one, else the bundled demo."""
    mine = USER_MODELS / f"{gesture}_lr.json"
    return (mine, True) if mine.exists() else (MODELS / f"{gesture}_lr.json", False)


# Frozen by analysis/model_select.py (leave-one-real-session-out, 11/26): top tie, simplest leader.
FEATURE_SET, WINDOW, LAM = "fast", 1.25, 8.0


def train(gesture: str, lam: float = LAM, feature_set: str = FEATURE_SET, W: float = WINDOW,
          personal: bool = False) -> dict:
    """Fit the detector. personal=True: only your sessions in data/me/, saved to data/me/models/."""
    paths = sessions_for(gesture, USER_SESSIONS if personal else None)
    if not paths:
        raise SystemExit(f"no {gesture} sessions found" + (" in data/me/sessions; run ./silent-speller setup" if personal else ""))
    Xs, ys = zip(*(session_dataset(p, feature_set, W) for p in paths))
    X, y = np.vstack(Xs), np.concatenate(ys)
    p_raw = cross_val_proba(lambda: LogisticRegression(lam=lam), X, y)
    # cross-fitted Platt: each window's calibrated score uses A, B fit on the OTHER folds
    p_oof = np.zeros_like(p_raw)
    for test in stratified_folds(y, 5, np.random.default_rng(1)):
        tr = np.setdiff1d(np.arange(len(y)), test)
        p_oof[test] = PlattScaler().fit(p_raw[tr], y[tr])(p_raw[test])
    yes = p_oof >= 0.5
    hits, miss = int((yes & (y == 1)).sum()), int((~yes & (y == 1)).sum())
    fa, cr = int((yes & (y == 0)).sum()), int((~yes & (y == 0)).sum())
    model = LogisticRegression(lam=lam).fit(X, y)
    platt = PlattScaler().fit(p_raw, y)
    out = dict(gesture=gesture, sessions=[p.name for p in paths], n=int(len(y)), lam=lam,
               feature_set=feature_set, window=W, platt_A=platt.A, platt_B=platt.B,
               features=feature_names(feature_set), w=model.w.tolist(), b=float(model.b),
               mean=model.mean.tolist(), std=model.std.tolist(),
               # Laplace-smoothed (Beta(1,1) posterior mean) held-out error rates
               miss_rate=(miss + 1) / (hits + miss + 2), false_alarm_rate=(fa + 1) / (fa + cr + 2),
               counts=dict(hits=hits, misses=miss, false_alarms=fa, correct_rejections=cr),
               p_gesture_oof=p_oof[y == 1].tolist(), p_rest_oof=p_oof[y == 0].tolist())
    dest = USER_MODELS if personal else MODELS
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{gesture}_lr.json").write_text(json.dumps(out, indent=1))
    print(f"trained {gesture}: n={len(y)} from {len(paths)} session(s), features={feature_set}, W={W}; "
          f"held-out m={out['miss_rate']:.3f} f={out['false_alarm_rate']:.3f}; Platt A={platt.A:.2f} B={platt.B:.2f}")
    return out


class LiveDetector:
    def __init__(self, gesture: str = "clench"):
        path, self.personal = model_path(gesture)
        d = json.loads(path.read_text())
        self.d = d
        self.w, self.b = np.array(d["w"]), d["b"]
        self.mean, self.std = np.array(d["mean"]), np.array(d["std"])
        self.m, self.f = d["miss_rate"], d["false_alarm_rate"]
        self.feature_set = d.get("feature_set", "base")
        self.window = d.get("window", 1.5)
        self.A, self.B = d.get("platt_A", 1.0), d.get("platt_B", 0.0)

    def prob(self, t: np.ndarray, x: np.ndarray, t0: float, t1: float) -> float | None:
        """P(gesture) for the window [t0, t1); None if too few samples (stream dropout)."""
        n_win = int(((t >= t0) & (t < t1)).sum())
        if n_win < 0.7 * 50 * (t1 - t0):
            return None
        z = (features(t, x, t0, t1, self.feature_set) - self.mean) / self.std
        s = self.A * (z @ self.w + self.b) + self.B      # Platt: recalibrated log-odds
        return float(1 / (1 + np.exp(-np.clip(s, -35, 35))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--gesture", default="clench")
    ap.add_argument("--personal", action="store_true", help="train on data/me/sessions only")
    a = ap.parse_args()
    train(a.gesture, personal=a.personal)
