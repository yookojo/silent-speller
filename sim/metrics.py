"""Typing metrics: edit distance, CER, correct chars/min, WPM, Wolpaw ITR."""
from __future__ import annotations

import numpy as np


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (insertions, deletions, substitutions cost 1)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(typed: str, target: str) -> float:
    return edit_distance(typed, target) / max(1, len(target))


def correct_chars_per_min(typed: str, target: str, seconds: float) -> float:
    return max(0, len(target) - edit_distance(typed, target)) / (seconds / 60)


def wpm(typed: str, seconds: float) -> float:
    """Standard convention: one word = 5 characters (spaces included)."""
    return (len(typed) / 5) / (seconds / 60)


def wolpaw_bits(n: int, p: float) -> float:
    """Bits per selection, Wolpaw et al.: assumes uniform symbols and uniformly spread errors."""
    if p >= 1:
        return float(np.log2(n))
    if p <= 1 / n:
        return 0.0
    return float(np.log2(n) + p * np.log2(p) + (1 - p) * np.log2((1 - p) / (n - 1)))


def itr_bits_per_min(n: int, accuracy: float, selections: int, seconds: float) -> float:
    return wolpaw_bits(n, accuracy) * selections / (seconds / 60)
