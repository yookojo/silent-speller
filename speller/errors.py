"""Online learning of the detector's miss and false-alarm rates with Beta posteriors (L14).

m = P(detector says no | user clenched),  f = P(detector says yes | user stayed still).
Prior: m ~ Beta(a_m, b_m), f ~ Beta(a_f, b_f), set from calibration counts but scaled down to a
modest strength so the live session can move them. Conjugate update: add the counts.

Labels come for free while typing: once a committed letter is "confirmed" (the next commit is
not a backspace), we know for every question asked about it whether the letter was in the
highlighted set (truth = gesture or rest) and what the detector said.

Survivorship bias: if we only learned from letters that survived, we would throw away exactly
the questions where a false alarm or miss produced a wrong letter, and underestimate m and f.
So questions from failed attempts at a text position are kept and labeled once the correct
letter at that position is confirmed. Backspace selections are labeled with truth = backspace.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class OnlineRates:
    a_m: float
    b_m: float
    a_f: float
    b_f: float
    history: list = field(default_factory=list)   # (n_updates, m_mean, f_mean, m_lo, m_hi, f_lo, f_hi)
    pending: tuple | None = None                  # (position, symbol, questions) awaiting confirmation
    buffer: dict = field(default_factory=dict)    # position -> questions from failed attempts

    @staticmethod
    def from_counts(hits, misses, false_alarms, correct_rejections, strength: float = 20.0) -> "OnlineRates":
        """Beta(1 + misses, 1 + hits) etc., rescaled so each prior holds `strength` pseudo-counts."""
        def scaled(bad, good):
            a, b = 1 + bad, 1 + good
            k = strength / (a + b)
            return a * k, b * k
        a_m, b_m = scaled(misses, hits)
        a_f, b_f = scaled(false_alarms, correct_rejections)
        r = OnlineRates(a_m, b_m, a_f, b_f)
        r._log()
        return r

    @property
    def m(self) -> float:
        return self.a_m / (self.a_m + self.b_m)

    @property
    def f(self) -> float:
        return self.a_f / (self.a_f + self.b_f)

    def interval(self, a, b, n=4000, seed=0):
        x = np.random.default_rng(seed).beta(a, b, n)
        return float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))

    def _log(self):
        n = len(self.history)
        self.history.append((n, self.m, self.f, *self.interval(self.a_m, self.b_m), *self.interval(self.a_f, self.b_f)))

    def update(self, gestured: bool, said_yes: bool) -> None:
        if gestured:
            if said_yes:
                self.b_m += 1
            else:
                self.a_m += 1
        else:
            if said_yes:
                self.a_f += 1
            else:
                self.b_f += 1

    def _label(self, sym: int, questions) -> int:
        for lit, yes in questions:
            self.update(bool(lit[sym]), bool(yes))
        return len(questions)

    def on_commit(self, symbol: int, questions: list[tuple[np.ndarray, bool]], is_backspace: bool,
                  position: int | None = None) -> int:
        """Call at every commit with the (highlighted-set, detector-said-yes) pairs for that commit.
        position = length of the text before this commit (needed to relabel failed attempts).
        Returns the number of labels added."""
        added = 0
        if is_backspace:
            from speller.decoder import BACKSPACE
            added += self._label(BACKSPACE, questions)          # the user meant backspace
            if self.pending is not None:                         # the pending letter was wrong:
                pos, _, qs = self.pending                        # keep its questions for relabeling
                self.buffer[pos] = qs
            self.pending = None
        else:
            if self.pending is not None:                         # previous letter survived: confirm it
                _, sym, qs = self.pending
                added += self._label(sym, qs)
            pos = position if position is not None else -1
            self.pending = (pos, symbol, self.buffer.pop(pos, []) + list(questions))
        if added:
            self._log()
        return added
