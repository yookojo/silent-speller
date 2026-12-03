"""Robot typist: types phrases through the SAME decoder used live, with simulated detector noise.

Evidence models
  HardEvidence(m, f)        detector says yes/no; misses with prob m, false alarms with prob f
  SoftSynthetic(d, bias)    calibrated detector output p; score z ~ N(+-d/2, 1) (gesture/rest),
                            p = sigmoid(d*z + bias)... (bias = 0 is calibrated for balanced classes)
  SoftEmpirical(p_rest, p_gest)  resamples real detector outputs from calibration windows

Strategies
  alpha50  uniform prior (no LM), highlight the alphabetical half of the posterior mass
  lm50     LM prior, highlight the set whose mass is closest to 0.5
  lmq      LM prior, highlight the set maximizing information gain (q* for this channel)

The robot always intends the next correct character, or backspace if the text has an error.

Usage:
    .venv/bin/python -m sim.simulate --m 0.15 --f 0.05 --phrases 40
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np

from sim.metrics import cer, correct_chars_per_min, edit_distance, itr_bits_per_min, wpm
from speller.decoder import BACKSPACE, N_SYM, SYMBOLS, Decoder
from speller.lm import load_lm, load_phrases
from speller.picker import Channel, alphabetical_half, choose_set


# ---------- evidence models ----------
class HardEvidence:
    soft = False

    def __init__(self, m: float, f: float):
        self.m, self.f = m, f
        self.channel = Channel.hard(m, f)

    def sample(self, gesture: bool, rng) -> bool:
        return bool(rng.random() < (1 - self.m if gesture else self.f))


class SoftSynthetic:
    """Gaussian scores with separation d; p is the exact calibrated posterior."""
    soft = True

    def __init__(self, d: float, n_ref: int = 20000, seed: int = 0):
        self.d = d
        rng = np.random.default_rng(seed)
        self.channel = Channel.from_scores(self._p(rng, False, n_ref), self._p(rng, True, n_ref))

    def _p(self, rng, gesture, n):
        z = rng.normal(self.d / 2 if gesture else -self.d / 2, 1, n)
        return 1 / (1 + np.exp(-self.d * z))

    def sample(self, gesture: bool, rng) -> float:
        return float(self._p(rng, gesture, 1)[0])


class SoftEmpirical:
    soft = True

    def __init__(self, p_rest: np.ndarray, p_gest: np.ndarray):
        self.p_rest, self.p_gest = np.asarray(p_rest), np.asarray(p_gest)
        self.channel = Channel.from_scores(self.p_rest, self.p_gest)

    def sample(self, gesture: bool, rng) -> float:
        pool = self.p_gest if gesture else self.p_rest
        return float(pool[rng.integers(len(pool))])


# ---------- one phrase ----------
@dataclass
class Timing:
    window: float = 1.5        # response window W (s)
    gap: float = 0.5           # time between windows (s)
    commit_pause: float = 0.5  # feedback pause after each commit (s)


def type_phrase(target: str, dec: Decoder, evidence, strategy: str, rng, timing: Timing,
                hard_rates: tuple[float, float] | None = None, max_seconds: float | None = None,
                max_group: int | None = None, rates=None, clip: float = 1e-3):
    """Type one phrase; returns a dict of per-phrase stats."""
    dec.start("")
    q_star = evidence.channel.q_star()[0]
    seconds, questions, commits, correct_commits, ig_sum = 0.0, 0, 0, 0, 0.0
    letter_q = []
    commit_log = []          # (seconds spent on this commit, correct?, was backspace?)
    t_last = 0.0
    max_seconds = max_seconds or 60 * len(target)  # cap ~1 min per character
    while dec.text != target and seconds < max_seconds:
        good = target.startswith(dec.text)
        intended = SYMBOLS.index(target[len(dec.text)]) if good else BACKSPACE
        post = dec.posterior
        if dec.n_questions == 0:
            surprisal_now = float(-np.log2(max(post[intended], 1e-12)))
        if strategy == "alpha50":
            in_set = alphabetical_half(post > 1e-6, post)
        elif strategy == "lm50":
            in_set = choose_set(post, 0.5)
        else:
            in_set = choose_set(post, q_star, evidence.channel, max_size=max_group)
        ig_sum += float(evidence.channel.info_gain(post[in_set].sum()))
        y = evidence.sample(bool(in_set[intended]), rng)
        if evidence.soft:
            dec.update_soft(in_set, y, clip=clip)
        else:
            m, f = (rates.m, rates.f) if rates is not None else (hard_rates or (evidence.m, evidence.f))
            dec.update_hard(in_set, y, m, f)
        letter_q.append((in_set.copy(), bool(y) if not evidence.soft else y >= 0.5))
        questions += 1
        seconds += timing.window + timing.gap
        if dec.ready_to_commit():
            pos_before = len(dec.text)
            s = dec.commit()
            if rates is not None:
                rates.on_commit(s, letter_q, s == BACKSPACE, position=pos_before)
            letter_q = []
            commits += 1
            correct_commits += int(s == intended)
            seconds += timing.commit_pause
            commit_log.append((seconds - t_last, s == intended, s == BACKSPACE, surprisal_now))
            t_last = seconds
    typed = dec.text
    return dict(target=target, typed=typed, seconds=seconds, questions=questions, commits=commits,
                accuracy=correct_commits / max(1, commits),
                cer=cer(typed, target), ccpm=correct_chars_per_min(typed, target, seconds),
                wpm=wpm(typed, seconds), done=typed == target,
                itr=itr_bits_per_min(N_SYM, correct_commits / max(1, commits), commits, seconds),
                q_per_commit=questions / max(1, commits), bits_per_gesture=ig_sum / max(1, questions),
                commit_log=commit_log)


def run(phrases, evidence, strategy, lm, tau=0.95, eps=0.02, timing=Timing(), seed=0,
        hard_rates=None, max_group=None):
    rng = np.random.default_rng(seed)
    dec = Decoder(lm if strategy != "alpha50" else None, eps=eps, tau=tau)
    return [type_phrase(p, dec, evidence, strategy, rng, timing, hard_rates, max_group=max_group) for p in phrases]


def bootstrap_ci(values, n_boot=2000, seed=0, stat=np.mean, level=0.95):
    """Percentile bootstrap CI for a statistic of IID per-phrase values."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(v[rng.integers(len(v), size=len(v))]) for _ in range(n_boot)])
    a = (1 - level) / 2
    return float(stat(v)), float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def summarize(rows):
    keys = ["ccpm", "wpm", "cer", "q_per_commit", "bits_per_gesture", "itr", "accuracy"]
    return {k: bootstrap_ci([r[k] for r in rows]) for k in keys} | {
        "done": float(np.mean([r["done"] for r in rows]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=float, default=0.15, help="miss rate (hard evidence)")
    ap.add_argument("--f", type=float, default=0.05, help="false-alarm rate (hard evidence)")
    ap.add_argument("--soft-d", type=float, default=None, help="use synthetic soft evidence")
    ap.add_argument("--phrases", type=int, default=40)
    ap.add_argument("--tau", type=float, default=0.95)
    args = ap.parse_args()
    lm = load_lm()
    phrases = load_phrases("dev.txt")[: args.phrases]
    ev = SoftSynthetic(args.soft_d) if args.soft_d else HardEvidence(args.m, args.f)
    qs, cap = ev.channel.q_star()
    print(f"channel: q* = {qs:.3f}, capacity = {cap:.3f} bits/gesture, IG(0.5) = "
          f"{float(ev.channel.info_gain(0.5)):.3f}")
    for strat in ("alpha50", "lm50", "lmq"):
        t0 = time.time()
        rows = run(phrases, ev, strat, lm, tau=args.tau)
        s = summarize(rows)
        fmt = lambda k, d=2: f"{s[k][0]:.{d}f} [{s[k][1]:.{d}f}, {s[k][2]:.{d}f}]"
        print(f"{strat:>8}: correct chars/min {fmt('ccpm')}  wpm {fmt('wpm')}  CER {fmt('cer', 3)}  "
              f"q/commit {fmt('q_per_commit')}  bits/gesture {fmt('bits_per_gesture', 3)}  "
              f"done {s['done']:.0%}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
