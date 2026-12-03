"""Gesture detectors written from scratch: Gaussian naive Bayes and logistic regression.

Gaussian naive Bayes (L22, L8-9): assume features are independent given the class, each Normal.
    log P(y | x) = log P(y) + sum_j log N(x_j; mu_{y,j}, sigma^2_{y,j}) + const
    MLE: mu = class sample mean, sigma^2 = class sample variance (+ small floor).

Logistic regression (L19-21): P(y=1 | x) = sigmoid(w . x + b), features standardized.
    MAP with a Gaussian prior on w (L2): maximize sum_i log P(y_i | x_i) - lam/2 ||w||^2
    gradient: sum_i (y_i - p_i) x_i - lam * w, by gradient ascent.
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


class GaussianNB:
    def fit(self, X, y):
        self.mu = np.array([X[y == c].mean(axis=0) for c in (0, 1)])
        var = np.array([X[y == c].var(axis=0) for c in (0, 1)])
        self.var = var + 1e-3 * X.var(axis=0).mean() + 1e-9
        self.log_prior = np.log(np.array([np.mean(y == 0), np.mean(y == 1)]))
        return self

    def predict_proba(self, X):
        ll = np.stack([(-0.5 * np.log(2 * np.pi * self.var[c]) - (X - self.mu[c]) ** 2 / (2 * self.var[c])).sum(axis=1)
                       + self.log_prior[c] for c in (0, 1)], axis=1)
        return sigmoid(ll[:, 1] - ll[:, 0])


class LogisticRegression:
    def __init__(self, lam: float = 1.0, lr: float = 0.05, iters: int = 3000):
        self.lam, self.lr, self.iters = lam, lr, iters

    def fit(self, X, y):
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-9
        Z = (X - self.mean) / self.std
        self.w, self.b = np.zeros(Z.shape[1]), 0.0
        n = len(y)
        for _ in range(self.iters):
            p = sigmoid(Z @ self.w + self.b)
            self.w += self.lr * ((Z.T @ (y - p)) / n - self.lam * self.w / n)
            self.b += self.lr * (y - p).mean()
        return self

    def predict_proba(self, X):
        return sigmoid(((X - self.mean) / self.std) @ self.w + self.b)


def stratified_folds(y, k, rng):
    idx = [rng.permutation(np.flatnonzero(y == c)) for c in (0, 1)]
    return [np.concatenate([i[f::k] for i in idx]) for f in range(k)]


def cross_val_proba(make_model, X, y, k=5, repeats=10, seed=0):
    """Out-of-fold P(gesture) for every window, averaged over repeated random k-fold splits."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(y))
    for _ in range(repeats):
        for test in stratified_folds(y, k, rng):
            train = np.setdiff1d(np.arange(len(y)), test)
            out[test] += make_model().fit(X[train], y[train]).predict_proba(X[test])
    return out / repeats


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def reliability(p, y, bins=5):
    """(mean predicted, observed frequency, count) per probability bin."""
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            rows.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return rows


class PlattScaler:
    """Recalibration (Platt scaling): logistic regression on the detector's own log-odds score.
        P(gesture | score s) = sigmoid(A * s + B)
    A, B by MLE with gradient ascent (L19-21), fit on HELD-OUT scores from realistic data.
    A < 1 shrinks overconfident scores toward 0.5; B shifts the decision point."""

    def __init__(self, iters: int = 5000, lr: float = 0.1, lam: float = 1e-3):
        self.iters, self.lr, self.lam = iters, lr, lam
        self.A, self.B = 1.0, 0.0

    @staticmethod
    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def fit(self, p_raw, y):
        s = self.logit(np.asarray(p_raw))
        for _ in range(self.iters):
            q = sigmoid(self.A * s + self.B)
            self.A += self.lr * (np.mean((y - q) * s) - self.lam * (self.A - 1))
            self.B += self.lr * np.mean(y - q)
        return self

    def __call__(self, p_raw):
        return sigmoid(self.A * self.logit(np.asarray(p_raw)) + self.B)
