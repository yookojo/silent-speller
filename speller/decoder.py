"""Bayesian decoder: posterior over the next symbol, updated after every noisy yes/no answer.

Symbols: 26 letters + space + backspace (index 27, shown as '<').

Prior for the next symbol given the typed text:
    P(<) = eps,   P(c) = (1 - eps) * P_LM(c | text)      (eps = 0 when nothing is typed)
Adaptive backspace prior (law of total probability): the user wants backspace exactly when the
last committed symbol was wrong, so P(<) = P(last commit wrong) = 1 - posterior it was committed
with, clipped to [eps_min, eps_max]. After a backspace (or with adaptive off), eps = eps_base.
Update after highlighting set S and observing evidence y (log space):
    log post(s) += log P(y | gesture)    if s in S
    log post(s) += log P(y | no gesture) if s not in S
then normalize. With soft evidence p = calibrated P(gesture | window) from a detector trained on
balanced data, P(window | gesture) / P(window | rest) = p / (1 - p), so in-set symbols are
multiplied by p and out-of-set symbols by 1 - p (the common factor cancels when normalizing).
Commit when max posterior >= tau, or after max_questions answers.

Evidence reuse after backspace: answers given while the user was choosing the letter at text
position k are evidence about that position, and they stay valid after the wrong letter there is
deleted (same context, same intended letter). So the decoder stores each position's log-likelihood
vectors; when a backspace returns to position k it restarts from
    log post = log prior + sum of stored log-likelihoods + log(reject) at the deleted letter,
where reject = P(user backspaces | that letter was what they wanted) is small (the deleted letter
was probably wrong, but a false backspace is possible). Evidence only accumulates; nothing is
double counted because the backspace question's own answers are about a different decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lm import ALPHABET, NGramLM

SYMBOLS = ALPHABET + "<"
N_SYM = len(SYMBOLS)  # 28
BACKSPACE = N_SYM - 1


def logsumexp(a: np.ndarray) -> float:
    m = a.max()
    return float(m + np.log(np.exp(a - m).sum()))


@dataclass
class Decoder:
    lm: NGramLM | None          # None = uniform prior (no language model)
    eps: float = 0.02           # base backspace prior
    adaptive_eps: bool = True   # P(<) = 1 - confidence of the last commit
    eps_min: float = 0.005
    eps_max: float = 0.5
    last_conf: float | None = None
    tau: float = 0.95           # commit threshold
    max_questions: int = 20
    text: str = ""
    logpost: np.ndarray = field(default=None, repr=False)
    n_questions: int = 0
    reuse_evidence: bool = True # keep answers about a position after deleting its letter
    reject: float = 0.1         # likelihood factor on the deleted letter when returning
    memory: dict = field(default_factory=dict, repr=False)   # position -> list of loglik vectors
    _cur: list = field(default_factory=list, repr=False)     # loglik vectors for the current symbol

    def __post_init__(self):
        self.reset_symbol()

    def prior(self) -> np.ndarray:
        p_lm = self.lm.probs(self.text) if self.lm is not None else np.full(27, 1 / 27)
        if not self.text:
            eps = 0.0
        elif self.adaptive_eps and self.last_conf is not None:
            eps = min(self.eps_max, max(self.eps_min, 1.0 - self.last_conf))
        else:
            eps = self.eps
        return np.append((1 - eps) * p_lm, eps)

    def reset_symbol(self, evidence: list | None = None) -> None:
        with np.errstate(divide="ignore"):
            self.logpost = np.log(self.prior())
        self._cur = list(evidence or [])
        for ll in self._cur:
            self.logpost = self.logpost + ll
        self.n_questions = 0

    def start(self, text: str = "") -> None:
        """Begin a new phrase: set the text, forget stored evidence."""
        self.text, self.last_conf = text, None
        self.memory.clear()
        self.reset_symbol()

    def _add(self, ll: np.ndarray) -> None:
        self.logpost = self.logpost + ll
        self._cur.append(ll)
        self.n_questions += 1

    @property
    def posterior(self) -> np.ndarray:
        return np.exp(self.logpost - logsumexp(self.logpost))

    def update_hard(self, in_set: np.ndarray, said_yes: bool, m: float, f: float) -> None:
        """Hard evidence: detector said yes/no; m = miss rate, f = false-alarm rate."""
        p_y_given_g = (1 - m) if said_yes else m
        p_y_given_r = f if said_yes else (1 - f)
        self._add(np.where(in_set, np.log(p_y_given_g), np.log(p_y_given_r)))

    def update_soft(self, in_set: np.ndarray, p_gesture: float, clip: float = 1e-3) -> None:
        """Soft evidence: calibrated detector probability of a gesture in this window."""
        p = float(np.clip(p_gesture, clip, 1 - clip))
        self._add(np.where(in_set, np.log(p), np.log(1 - p)))

    def ready_to_commit(self) -> bool:
        return self.posterior.max() >= self.tau or self.n_questions >= self.max_questions

    def commit(self) -> int:
        """Commit the MAP symbol, update the text, and reset the posterior for the next one."""
        post = self.posterior
        s = int(np.argmax(post))
        if s == BACKSPACE:
            if not self.text:
                self.reset_symbol()
                return s
            deleted = SYMBOLS.index(self.text[-1])
            self.text = self.text[:-1]
            self.last_conf = None
            old = self.memory.pop(len(self.text), []) if self.reuse_evidence else []
            if self.reuse_evidence:
                rej = np.zeros(N_SYM)
                rej[deleted] = np.log(self.reject)
                old = old + [rej]
            self.reset_symbol(old)
        else:
            self.memory[len(self.text)] = self._cur
            self.text += SYMBOLS[s]
            self.last_conf = float(post[s])
            self.reset_symbol()
        return s
