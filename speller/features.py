"""Window features from AirPods motion (all hand-written numpy).

A window is the response window [t_start, t_end). Baseline = per-channel median over the
0.5 s before the window, subtracted so slow posture drift does not count as a gesture.
"""
from __future__ import annotations

import csv
import json
import pathlib

import numpy as np

from speller.stream import CHANNELS

ROT = [CHANNELS.index(c) for c in ("rx", "ry", "rz")]
ACC = [CHANNELS.index(c) for c in ("ax", "ay", "az")]
ATT = [CHANNELS.index(c) for c in ("pitch", "roll", "yaw")]
N_BINS = 3


def load_session(path: pathlib.Path):
    path = pathlib.Path(path)
    m = np.genfromtxt(path / "motion.csv", delimiter=",", skip_header=1, usecols=range(1 + len(CHANNELS)))
    with open(path / "events.csv") as f:
        events = list(csv.DictReader(f))
    meta = json.loads((path / "meta.json").read_text())
    return m[:, 0], m[:, 1:], events, meta


def window_features(t: np.ndarray, x: np.ndarray, t0: float, t1: float) -> np.ndarray:
    pre = x[(t >= t0 - 0.5) & (t < t0)]
    w = x[(t >= t0) & (t < t1)]
    base = np.median(pre, axis=0) if len(pre) else w[0]
    d = w - base
    rot, acc = d[:, ROT], d[:, ACC]
    rmag, amag = np.linalg.norm(rot, axis=1), np.linalg.norm(acc, axis=1)
    feats = []
    feats += list(np.log(1e-4 + np.abs(rot).max(axis=0)))          # peak |rotation rate| per axis
    feats += list(np.log(1e-5 + np.abs(acc).max(axis=0)))          # peak |user accel| per axis
    feats += list(np.log(1e-4 + np.degrees(np.ptp(d[:, ATT], axis=0))))  # attitude range per axis (deg)
    for b in np.array_split(np.arange(len(d)), N_BINS):            # energy over time
        feats.append(np.log(1e-6 + (rmag[b] ** 2).mean()))
        feats.append(np.log(1e-8 + (amag[b] ** 2).mean()))
    feats.append(np.log(1e-4 + np.abs(np.diff(rmag)).sum()))       # jerkiness of rotation
    # fast vs slow: a clench is a brief sharp spike; head turns/nods are slower and larger.
    k = 9  # ~0.18 s moving average at 50 Hz
    kern = np.ones(k) / k
    slow = np.stack([np.convolve(rot[:, j], kern, mode="same") for j in range(3)], axis=1)
    fast = rot - slow
    e_fast, e_slow = (fast ** 2).sum(), (slow ** 2).sum()
    feats.append(np.log(1e-6 + e_fast))
    feats.append(np.log(1e-6 + e_slow))
    feats.append(np.log((1e-6 + e_fast) / (1e-6 + e_slow)))
    # number of separate motion bursts (talking = many, clench = one)
    thr = max(0.05, 3 * np.median(rmag))
    above = rmag > thr
    feats.append(float(np.sum(above[1:] & ~above[:-1])))
    return np.array(feats)


def _highpass(sig: np.ndarray, k: int = 5) -> np.ndarray:
    """Signal minus its k-sample moving average: keeps fast spikes, removes slow head motion."""
    kern = np.ones(k) / k
    return sig - np.stack([np.convolve(sig[:, j], kern, mode="same") for j in range(sig.shape[1])], axis=1)


def pre_features(t, x, t0, length: float = 1.0) -> list[float]:
    """Nuisance proxy: how much the head was ALREADY moving in the second before the window."""
    w = x[(t >= t0 - length) & (t < t0)]
    if len(w) < 5:
        return [0.0, 0.0, 0.0]
    d = w[:, ROT] - np.median(w[:, ROT], axis=0)
    mag = np.linalg.norm(d, axis=1)
    return [np.log(1e-6 + (mag ** 2).mean()), np.log(1e-4 + mag.max()), np.log(1e-4 + mag[-10:].max())]


def fast_features(t, x, t0, t1) -> list[float]:
    """High-passed rotation/acceleration inside the window (uses no data after t1)."""
    m = (t >= t0 - 0.3) & (t < t1)
    tt, xx = t[m], x[m]
    r, a = _highpass(xx[:, ROT]), _highpass(xx[:, ACC])
    w = tt >= t0
    rm, am = np.linalg.norm(r[w], axis=1), np.linalg.norm(a[w], axis=1)
    med = np.median(rm)
    return [np.log(1e-5 + rm.max()), np.log(1e-6 + (rm ** 2).mean()), np.log(1e-6 + am.max()),
            np.log(1e-8 + (am ** 2).mean()), np.log(1e-5 + rm.max()) - np.log(1e-5 + med),
            float((rm > 3 * med).sum())]


PRE_NAMES = ["pre_rot_energy", "pre_rot_peak", "pre_rot_peak_last0.2s"]
FAST_NAMES = ["hp_rot_peak", "hp_rot_energy", "hp_acc_peak", "hp_acc_energy", "hp_rot_peak_over_median",
              "hp_rot_n_spikes"]
FEATURE_SETS = ("base", "pre", "fast", "all")


def features(t, x, t0, t1, feature_set: str = "base") -> np.ndarray:
    f = list(window_features(t, x, t0, t1))
    if feature_set in ("pre", "all"):
        f += pre_features(t, x, t0)
    if feature_set in ("fast", "all"):
        f += fast_features(t, x, t0, t1)
    return np.array(f)


def feature_names(feature_set: str = "base") -> list[str]:
    n = list(FEATURE_NAMES)
    if feature_set in ("pre", "all"):
        n += PRE_NAMES
    if feature_set in ("fast", "all"):
        n += FAST_NAMES
    return n


FEATURE_NAMES = (["peak_rx", "peak_ry", "peak_rz", "peak_ax", "peak_ay", "peak_az",
                  "range_pitch", "range_roll", "range_yaw"]
                 + [f"{k}_bin{b}" for b in range(N_BINS) for k in ("rot_energy", "acc_energy")]
                 + ["rot_jerk", "fast_energy", "slow_energy", "fast_slow_ratio", "n_bursts"])


def session_dataset(path, feature_set: str = "base", W: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    t, x, events, _ = load_session(path)
    X, y = [], []
    for e in events:
        if e["valid"] != "1":
            continue
        t0 = float(e["t_start"])
        X.append(features(t, x, t0, t0 + W if W else float(e["t_end"]), feature_set))
        y.append(1 if e["label"] == "gesture" else 0)
    return np.array(X), np.array(y)
