"""Character n-gram language model with add-alpha (Laplace) smoothing, written from scratch.

Alphabet: 26 letters + space (27 symbols). Backspace is added by the decoder, not here.

P(next = c | previous n-1 chars h) = (count(h, c) + alpha) / (count(h) + 27 * alpha)

Optional linear interpolation across orders:
P(c | h) = sum_k lambda_k * P_k(c | last k-1 chars of h)

Bits per character on text x_1..x_N = -(1/N) * sum_i log2 P(x_i | x_{i-n+1..i-1}).
This is the numerator of the north-star equation.

Usage:
    .venv/bin/python -m speller.lm prepare     # build data/corpus/{train,heldout}.txt
    .venv/bin/python -m speller.lm evaluate    # bits/char table by order and alpha (E2)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import numpy as np

ALPHABET = "abcdefghijklmnopqrstuvwxyz "
V = len(ALPHABET)  # 27
SPACE = ALPHABET.index(" ")
ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"
PHRASES = ROOT / "data" / "phrases"


def normalize(text: str) -> str:
    text = text.lower().replace("’", "").replace("'", "")  # don't -> dont
    text = re.sub(r"[^a-z]+", " ", text)
    return re.sub(r" +", " ", text).strip()


def encode(text: str) -> np.ndarray:
    lut = np.full(256, -1, dtype=np.int64)
    for i, ch in enumerate(ALPHABET):
        lut[ord(ch)] = i
    arr = lut[np.frombuffer(text.encode("ascii"), dtype=np.uint8)]
    assert (arr >= 0).all(), "text must be normalized first"
    return arr


def strip_gutenberg(raw: str) -> str:
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", raw, re.S | re.I)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", raw, re.I)
    return raw[start.end() if start else 0: end.start() if end else len(raw)]


def prepare(heldout_frac: float = 0.1) -> None:
    """Normalize books, remove every phrase-set phrase, split each book train/held-out."""
    phrases = set()
    for name in ("test_pool.txt", "dev.txt"):
        phrases |= {p for p in (PHRASES / name).read_text().splitlines() if p}
    train, held = [], []
    removed = 0
    for path in sorted((CORPUS / "raw").glob("pg*.txt")):
        text = normalize(strip_gutenberg(path.read_text(encoding="utf-8", errors="ignore")))
        for p in phrases:  # exclude test (and dev) phrases from LM training
            if p in text:
                removed += text.count(p)
                text = text.replace(p, " ")
        text = re.sub(r" +", " ", text)
        cut = int(len(text) * (1 - heldout_frac))
        cut = text.rfind(" ", 0, cut)
        train.append(text[:cut]); held.append(text[cut + 1:])
    (CORPUS / "train.txt").write_text(" ".join(train))
    (CORPUS / "heldout.txt").write_text(" ".join(held))
    print(f"train {sum(map(len, train)):,} chars, held-out {sum(map(len, held)):,} chars, "
          f"phrase occurrences removed: {removed}")


class NGramLM:
    """Add-alpha n-gram model; contexts are hashed as base-27 integers."""

    def __init__(self, order: int, alpha: float = 0.1, lambdas: list[float] | None = None):
        self.order, self.alpha = order, alpha
        # lambdas[k] weights the order-(k+1) model; None = pure order-n model
        self.lambdas = None if lambdas is None else np.asarray(lambdas, float)
        self.tables: list[tuple[dict[int, int], np.ndarray]] = []

    def fit(self, text: str | np.ndarray) -> "NGramLM":
        x = encode(text) if isinstance(text, str) else text
        x = np.concatenate([np.full(self.order - 1, SPACE), x])  # pad start with spaces
        self.tables = []
        for k in range(1, self.order + 1):  # k = n-gram order, context length k-1
            ctx = np.zeros(len(x) - self.order + 1, dtype=np.int64)
            for j in range(k - 1):  # context = chars at positions i-(k-1) .. i-1
                ctx = ctx * V + x[self.order - k + j: len(x) - k + 1 + j]
            nxt = x[self.order - 1:]
            uniq, inv = np.unique(ctx, return_inverse=True)
            counts = np.zeros((len(uniq), V))
            np.add.at(counts, (inv, nxt), 1)
            self.tables.append(({int(c): r for r, c in enumerate(uniq)}, counts))
        return self

    def _ctx_id(self, hist: np.ndarray, k: int) -> int:
        cid = 0
        for c in hist[len(hist) - (k - 1):] if k > 1 else []:
            cid = cid * V + int(c)
        return cid

    def _probs_k(self, hist: np.ndarray, k: int) -> np.ndarray:
        index, counts = self.tables[k - 1]
        row = index.get(self._ctx_id(hist, k))
        c = counts[row] if row is not None else np.zeros(V)
        return (c + self.alpha) / (c.sum() + V * self.alpha)

    def probs(self, history: str | np.ndarray) -> np.ndarray:
        """P(next char | history) over the 27-symbol alphabet."""
        h = encode(history) if isinstance(history, str) else np.asarray(history)
        h = np.concatenate([np.full(self.order - 1, SPACE), h])
        if self.lambdas is None:
            return self._probs_k(h, self.order)
        return sum(l * self._probs_k(h, k + 1) for k, l in enumerate(self.lambdas) if l > 0)

    def bits_per_char(self, text: str, max_chars: int | None = None) -> float:
        x = encode(text)
        if max_chars:
            x = x[:max_chars]
        if self.lambdas is None:
            logp = self._logprobs_vectorized(x, self.order)
        else:
            p = sum(l * np.exp(self._logprobs_vectorized(x, k + 1))
                    for k, l in enumerate(self.lambdas) if l > 0)
            logp = np.log(p)
        return float(-logp.mean() / np.log(2))

    def _logprobs_vectorized(self, x: np.ndarray, k: int) -> np.ndarray:
        """log P_k(x_i | context) for every position, padding the start with spaces."""
        xp = np.concatenate([np.full(self.order - 1, SPACE), x])
        ctx = np.zeros(len(x), dtype=np.int64)
        for j in range(k - 1):
            ctx = ctx * V + xp[self.order - k + j: len(xp) - k + 1 + j]
        index, counts = self.tables[k - 1]
        rows = np.array([index.get(int(c), -1) for c in ctx])
        known = rows >= 0
        num = np.full(len(x), self.alpha)
        den = np.full(len(x), V * self.alpha)
        num[known] += counts[rows[known], x[known]]
        den[known] += counts[rows[known]].sum(axis=1)
        return np.log(num / den)

    def phrase_bits(self, phrases: list[str]) -> float:
        """Bits/char over phrases, each typed from an empty context, including the trailing space."""
        total_bits, total_chars = 0.0, 0
        for p in phrases:
            x = encode(p + " ")
            total_bits += -self.logprob_sequence(x) / np.log(2)
            total_chars += len(x)
        return total_bits / total_chars

    def logprob_sequence(self, x: np.ndarray) -> float:
        if self.lambdas is None:
            return float(self._logprobs_vectorized(x, self.order).sum())
        p = sum(l * np.exp(self._logprobs_vectorized(x, k + 1))
                for k, l in enumerate(self.lambdas) if l > 0)
        return float(np.log(p).sum())


def load_text(name: str) -> str:
    return (CORPUS / name).read_text()


def load_phrases(name: str) -> list[str]:
    return [p for p in (PHRASES / name).read_text().splitlines() if p]


def fit_interpolation(train: str, dev_phrases: list[str], order: int, alpha: float,
                      steps: int = 3) -> list[float]:
    """Choose interpolation weights by coordinate search on dev bits/char (simple, no EM)."""
    lm = NGramLM(order, alpha, [1.0 / order] * order).fit(train)
    grid = np.linspace(0, 1, 21)
    lam = np.full(order, 1.0 / order)
    for _ in range(steps):
        for k in range(order):
            best = None
            for g in grid:
                trial = lam.copy(); trial[k] = g
                if trial.sum() == 0:
                    continue
                trial = trial / trial.sum()
                lm.lambdas = trial
                b = lm.phrase_bits(dev_phrases)
                if best is None or b < best[0]:
                    best = (b, trial)
            lam = best[1]
    return lam.tolist()


def evaluate() -> dict:
    train, held = load_text("train.txt"), load_text("heldout.txt")
    dev = load_phrases("dev.txt")
    rows = []
    print(f"{'order':>5} {'alpha':>6} {'heldout b/c':>12} {'dev-phrase b/c':>15}")
    for order in range(1, 7):
        lm = NGramLM(order).fit(train)
        for alpha in (0.01, 0.05, 0.1, 0.5, 1.0):
            lm.alpha = alpha
            hb = lm.bits_per_char(held, max_chars=300_000)
            db = lm.phrase_bits(dev)
            rows.append(dict(order=order, alpha=alpha, heldout=hb, dev=db))
            print(f"{order:>5} {alpha:>6} {hb:>12.3f} {db:>15.3f}")
    best = min(rows, key=lambda r: r["dev"])
    print(f"\nbest single-order on dev phrases: {best}")
    lam = fit_interpolation(train, dev, order=best["order"] + 1 if best["order"] < 6 else 6,
                            alpha=best["alpha"])
    order_i = len(lam)
    lm = NGramLM(order_i, best["alpha"], lam).fit(train)
    interp = dict(order=order_i, alpha=best["alpha"], lambdas=lam,
                  heldout=lm.bits_per_char(held, 300_000), dev=lm.phrase_bits(dev))
    print(f"interpolated: {interp}")
    out = dict(uniform_bits=float(np.log2(V)), grid=rows, best_single=best, interpolated=interp)
    (ROOT / "data" / "models" / "lm.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "evaluate"])
    a = ap.parse_args()
    prepare() if a.cmd == "prepare" else evaluate()


def load_lm(config: dict | None = None) -> NGramLM:
    """Frozen LM (interpolated config from data/models/lm.json unless given), pickled cache."""
    import pickle
    if config is None:
        cfg = json.loads((ROOT / "data" / "models" / "lm.json").read_text())["interpolated"]
        config = dict(order=cfg["order"], alpha=cfg["alpha"], lambdas=cfg["lambdas"])
    key = f"lm_o{config['order']}_a{config['alpha']}_{'interp' if config.get('lambdas') else 'single'}.pkl"
    cache = CORPUS / key
    if cache.exists():
        lm = pickle.loads(cache.read_bytes())
        lm.lambdas = None if config.get("lambdas") is None else np.asarray(config["lambdas"])
        return lm
    lm = NGramLM(config["order"], config["alpha"], config.get("lambdas")).fit(load_text("train.txt"))
    cache.write_bytes(pickle.dumps(lm))
    return lm
