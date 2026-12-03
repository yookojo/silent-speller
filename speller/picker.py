"""Noisy yes/no channel model, information gain, q*, and highlighted-set construction.

A channel is described by the distribution of the observed evidence Y given the truth:
    P0[k] = P(Y = k | user did NOT gesture)   (letter not in highlighted set)
    P1[k] = P(Y = k | user gestured)          (letter in highlighted set)
Hard evidence is the 2-outcome case: P0 = [1-f, f], P1 = [m, 1-m] with
miss rate m and false-alarm rate f. Soft evidence uses binned detector outputs.

If the highlighted set holds posterior mass q, then
    IG(q) = H(q*P1 + (1-q)*P0) - [q*H(P1) + (1-q)*H(P0)]
which for the hard channel is
    IG(q) = Hb(q(1-m) + (1-q)f) - [q*Hb(m) + (1-q)*Hb(f)].
IG is the expected drop in entropy of the next-symbol posterior from one gesture.
Its maximum over q (at q*) is the channel capacity: the most bits one gesture can deliver.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    p = np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, -p * np.log2(p), 0.0)
    return t.sum(axis=axis)


def binary_entropy(p) -> np.ndarray:
    p = np.asarray(p, float)
    return entropy(np.stack([p, 1 - p], axis=-1))


@dataclass
class Channel:
    P0: np.ndarray  # evidence distribution given "no gesture"
    P1: np.ndarray  # evidence distribution given "gesture"

    @staticmethod
    def hard(m: float, f: float) -> "Channel":
        return Channel(np.array([1 - f, f]), np.array([m, 1 - m]))

    @staticmethod
    def from_scores(p_rest: np.ndarray, p_gest: np.ndarray, bins: int = 20) -> "Channel":
        """Soft channel from calibrated detector outputs on rest and gesture windows."""
        edges = np.linspace(0, 1, bins + 1)
        h0 = np.histogram(p_rest, edges)[0] + 0.5  # +0.5: Laplace-style smoothing of bins
        h1 = np.histogram(p_gest, edges)[0] + 0.5
        return Channel(h0 / h0.sum(), h1 / h1.sum())

    def info_gain(self, q) -> np.ndarray:
        q = np.asarray(q, float)[..., None]
        mix = q * self.P1 + (1 - q) * self.P0
        return entropy(mix) - (q[..., 0] * entropy(self.P1) + (1 - q[..., 0]) * entropy(self.P0))

    def q_star(self, grid: int = 2001) -> tuple[float, float]:
        """(q*, capacity in bits/gesture) by dense grid search over q in [0, 1]."""
        qs = np.linspace(0, 1, grid)
        ig = self.info_gain(qs)
        i = int(np.argmax(ig))
        return float(qs[i]), float(ig[i])


def choose_set(posterior: np.ndarray, target_q: float, channel: Channel | None = None,
               max_size: int | None = None) -> np.ndarray:
    """Boolean mask of symbols to highlight, with total posterior mass close to target_q.

    Candidates: every prefix of the symbols sorted by posterior (largest first), plus a
    greedy subset-sum fill (add each symbol, largest first, if it does not overshoot).
    Returns the candidate whose mass gives the highest information gain (or, without a
    channel, the mass closest to target_q). Never highlights all or none of the symbols.
    max_size: only consider sets with at most this many symbols (the complement of every
    candidate is also considered), so the highlighted group stays short enough to read.
    """
    order = np.argsort(-posterior)
    cands = []
    cum = np.cumsum(posterior[order])
    for j in range(1, len(order)):  # prefixes of size 1..n-1
        mask = np.zeros(len(posterior), bool); mask[order[:j]] = True
        cands.append((cum[j - 1], mask))
    mask = np.zeros(len(posterior), bool); q = 0.0
    for i in order:
        if q + posterior[i] <= target_q + 1e-12:
            mask[i] = True; q += posterior[i]
    if 0 < mask.sum() < len(posterior):
        cands.append((q, mask))
    if max_size is not None:
        cands += [(1 - c[0], ~c[1]) for c in cands]
        cands = [c for c in cands if c[1].sum() <= max_size]
    if channel is not None:
        scores = channel.info_gain(np.array([c[0] for c in cands]))
        return cands[int(np.argmax(scores))][1]
    return min(cands, key=lambda c: abs(c[0] - target_q))[1]


def alphabetical_half(alive: np.ndarray, posterior: np.ndarray) -> np.ndarray:
    """Baseline without a language model: highlight the first half (alphabetically) of the
    symbols still above a small posterior floor (a binary search over the alphabet)."""
    idx = np.flatnonzero(alive)
    if len(idx) <= 1:
        idx = np.argsort(-posterior)[:2]
    # split by posterior mass in alphabetical order (under a uniform prior this is a 50/50 split)
    cum = np.cumsum(posterior[idx]) / posterior[idx].sum()
    k = max(1, min(len(idx) - 1, int(np.searchsorted(cum, 0.5)) + 1))
    mask = np.zeros(len(posterior), bool); mask[idx[:k]] = True
    return mask
