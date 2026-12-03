"""Live speller session: decoder + question picker + evidence source + panel + typing log.

Evidence sources
  --robot "phrase"   simulated user with hard-channel noise (m, f) types the phrase (demo, UI checks)
  --manual           press g on the panel during the response window = gesture (practice, no AirPods)
  --live             AirPods motion -> trained detector (data/models/<gesture>_lr.json) -> soft evidence

Panel keys: space start/pause, g gesture (manual), r slow replay of the last letter,
p presentation mode, t theme, Esc pause, q quit panel.

    open panel/build/Panel.app
    .venv/bin/python -m speller.app --robot "good morning"
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import time

import numpy as np

from speller.decoder import BACKSPACE, SYMBOLS, Decoder
from speller.lm import load_lm
from speller.picker import Channel, alphabetical_half, choose_set
from speller.ui_bridge import PanelLink
from speller.stream import MotionStream
from speller.errors import OnlineRates

ROOT = pathlib.Path(__file__).resolve().parents[1]


class Session:
    def __init__(self, args):
        self.a = args
        self.link = PanelLink()
        self.lm = None if args.strategy == "alpha50" else load_lm()
        self.dec = Decoder(self.lm, eps=args.eps, tau=args.tau)
        self.m, self.f = args.m, args.f
        self.channel = Channel.hard(self.m, self.f)
        self.det = self.stream = None
        if args.live:
            from speller.live import LiveDetector
            self.det = LiveDetector(args.gesture)
            self.m, self.f = self.det.m, self.det.f
            # soft channel from held-out detector outputs, for choosing the highlighted set
            self.channel = Channel.from_scores(np.array(self.det.d["p_rest_oof"]),
                                               np.array(self.det.d["p_gesture_oof"]), bins=5)
            self.stream = MotionStream().start()
            c = self.det.d["counts"]
            self.rates = OnlineRates.from_counts(c["hits"], c["misses"], c["false_alarms"], c["correct_rejections"])
        else:
            # robot/manual: the decoder uses the fixed m, f; the panel still learns them from the answers
            n = 100
            self.rates = OnlineRates.from_counts((1 - self.m) * n, self.m * n, self.f * n, (1 - self.f) * n)
        self.letter_q: list = []
        self.rates_n0 = self.rates_mass()   # pseudo-counts in the prior; the rest are labels learned live
        self.q_star = self.channel.q_star()[0]
        self.rng = np.random.default_rng(args.seed)
        self.running = args.autostart
        self.t_start = None
        self.n_q = 0
        self.n_commits = 0
        self.ig_sum = 0.0
        self.letter_steps: list[dict] = []   # steps of the letter in progress
        self.last_letter: list[dict] = []    # steps of the last committed letter (for replay)
        self.letter_prior = self.dec.posterior.copy()   # posterior before the first gesture of this letter
        self.last_prior = self.letter_prior
        self.last_symbol: int | None = None
        self.ig_hist: list[float] = []       # expected bits per question, whole session
        self.capacity = float(self.channel.q_star()[1])
        qs = np.linspace(0, 1, 51)
        self.ig_curve = [round(float(v), 4) for v in self.channel.info_gain(qs)]
        self.cur_q: float | None = None      # highlighted posterior mass of the current question
        self.bits_typed: list[float] = []    # surprisal -log2 P_LM(char | text before) per typed char
        self.commit_q: list[int] = []        # gestures spent on each commit (measured)
        self.pred: dict | None = None        # simulated gestures per commit (filled by a thread)
        self._boot_cache: tuple | None = None
        import threading
        threading.Thread(target=self.predict, daemon=True).start()
        bits = None
        try:
            import json
            bits = json.loads((ROOT / "data" / "models" / "lm.json").read_text())["interpolated"]["dev"]
        except Exception:
            pass
        self.bits_needed = bits or 2.3
        logdir = ROOT / "data" / "typing"
        logdir.mkdir(parents=True, exist_ok=True)
        self.logf = open(logdir / f"typing_log-{time.strftime('%Y%m%d-%H%M%S')}.csv", "w", newline="")
        self.log = csv.writer(self.logf)
        self.log.writerow(["t", "text_before", "question", "lit", "evidence", "intended",
                           "posterior_after", "committed", "text_after"])
        stamp = time.strftime('%Y%m%d-%H%M%S')
        self.rates_f = open(logdir / f"rates_log-{stamp}.csv", "w", newline="")
        self.rates_log = csv.writer(self.rates_f)
        self.rates_log.writerow(["t", "m_mean", "f_mean", "m_lo", "m_hi", "f_lo", "f_hi"])

    # ---- panel messages ----
    def stats(self):
        mins = (time.monotonic() - self.t_start) / 60 if self.t_start else 0
        bpg = self.ig_sum / self.n_q if self.n_q else self.channel.q_star()[1]
        cpm = self.n_commits / mins if mins > 0 else None
        return dict(bits_per_gesture=round(bpg, 3), chars_per_min=None if cpm is None else round(cpm, 2),
                    bits_needed=round(self.bits_needed, 2), gestures_per_letter=round(self.bits_needed / bpg, 2),
                    measured_gpl=round(self.n_q / self.n_commits, 2) if self.n_commits else None)

    def present(self, steps=None, prior=None, done: int | None = None, upto: int | None = None,
                q: float | None = None, text: str | None = None) -> dict:
        """Everything presentation mode draws about the Bayes story.
        steps/prior: the letter to show (default: the one in progress, or the last one if none yet).
        upto: show only the first `upto` steps (slow replay)."""
        if steps is None:
            if self.letter_steps or not self.last_letter:
                steps, prior, done = self.letter_steps, self.letter_prior, None
            else:
                steps, prior, done = self.last_letter, self.last_prior, self.last_symbol
        if upto is not None:
            steps = steps[:upto]
        posts = [prior] + [st["post"] for st in steps]
        cur = posts[-1]
        top = [int(i) for i in np.argsort(-cur)[:3]]
        if done is not None and done in top:
            top.remove(done); top.insert(0, done)
        nz = cur[cur > 0]
        last = steps[-1] if steps else None
        return dict(
            done=done, tau=self.dec.tau,
            entropy=round(float(-(nz * np.log2(nz)).sum()), 3),
            traj=[dict(sym=i, p=[round(float(q[i]), 4) for q in posts]) for i in top],
            answers=[dict(yes=bool(st["yes"]), conf=round(float(st["p"]), 3)) for st in steps],
            update=None if last is None else dict(yes=bool(last["yes"]), like_in=round(last["like_in"], 4),
                                                  like_out=round(last["like_out"], 4), soft=last["soft"]),
            bpg=[round(x, 3) for x in self.ig_hist[-48:]], capacity=round(self.capacity, 3),
            q=self.cur_q if q is None else (None if q < 0 else q), q_star=round(self.q_star, 4), ig_curve=self.ig_curve,
            bits=[round(b, 2) for b in self.bits_typed[:len(self.dec.text if text is None else text)]],
            lm_bits=round(self.bits_needed, 3), pred=self.prediction(),
            beta=dict(m=[round(self.rates.a_m, 2), round(self.rates.b_m, 2)],
                      f=[round(self.rates.a_f, 2), round(self.rates.b_f, 2)], n=int(round(self.rates_mass() - self.rates_n0))),
        )

    def predict(self, n_phrases: int = 30, seed: int = 109):
        """Simulate THIS configuration (channel, decoder, tau, picker) on held-out dev phrases, never the
        sealed test pool, and keep the mean and SD of gestures per commit. The CLT then gives the 95%
        band for the mean over however many letters have been typed."""
        try:
            from sim.simulate import HardEvidence, SoftEmpirical, Timing, type_phrase
            from speller.lm import load_phrases
            if self.a.live:
                ev = SoftEmpirical(np.array(self.det.d["p_rest_oof"]), np.array(self.det.d["p_gesture_oof"]))
                ev.channel = self.channel   # same binned channel the live picker uses
                clip = self.a.evidence_clip
            else:
                ev, clip = HardEvidence(self.m, self.f), 1e-3
            rng = np.random.default_rng(seed)
            phrases = load_phrases("dev.txt")
            phrases = [phrases[i] for i in rng.choice(len(phrases), n_phrases, replace=False)]
            dec = Decoder(self.lm, eps=self.a.eps, tau=self.a.tau)
            counts = []
            for ph in phrases:   # Timing(1, 0, 0): seconds per commit == gestures per commit
                r = type_phrase(ph, dec, ev, self.a.strategy, rng, Timing(1.0, 0.0, 0.0),
                                max_group=self.a.max_group, clip=clip)
                counts += [c[0] for c in r["commit_log"]]
            c = np.array(counts, float)
            self.pred = dict(mu=round(float(c.mean()), 3), sd=round(float(c.std(ddof=1)), 3),
                             n_sim=len(c), phrases=n_phrases)
        except Exception as e:  # the panel just won't show the band
            print("prediction failed:", repr(e))

    def prediction(self) -> dict | None:
        """Predicted band (CLT) vs measured mean with a percentile bootstrap CI, for gestures per commit."""
        if self.pred is None:
            return None
        n = len(self.commit_q)
        out = dict(mu=self.pred["mu"], n=n, n_sim=self.pred["n_sim"])
        if n >= 1:
            half = 1.96 * self.pred["sd"] / np.sqrt(n)
            out.update(band_lo=round(self.pred["mu"] - half, 3), band_hi=round(self.pred["mu"] + half, 3))
        if n >= 2:
            if self._boot_cache is None or self._boot_cache[0] != n:
                v = np.array(self.commit_q, float)
                boots = v[np.random.default_rng(0).integers(n, size=(2000, n))].mean(axis=1)
                self._boot_cache = (n, float(v.mean()), float(np.quantile(boots, .025)), float(np.quantile(boots, .975)))
            _, mean, lo, hi = self._boot_cache
            out.update(mean=round(mean, 3), lo=round(lo, 3), hi=round(hi, 3))
        return out

    def rates_mass(self) -> float:
        r = self.rates
        return r.a_m + r.b_m + r.a_f + r.b_f

    def record_step(self, before, lit, yes, p, like_in, like_out, soft, ig):
        self.letter_steps.append(dict(text=before, lit=lit.copy(), yes=yes, p=p, q=self.cur_q, like_in=float(like_in),
                                      like_out=float(like_out), soft=soft, post=self.dec.posterior.copy()))
        self.letter_q.append((lit.copy(), yes))
        self.ig_hist.append(float(ig))

    def after_commit(self, sym, before):
        self.commit_q.append(len(self.letter_steps))
        if sym == BACKSPACE:
            self.bits_typed = self.bits_typed[:len(self.dec.text)]
        elif self.lm is not None:
            p = float(self.lm.probs(before)[sym])
            self.bits_typed = self.bits_typed[:len(before)] + [float(-np.log2(max(p, 1e-12)))]
        self.last_letter, self.letter_steps = self.letter_steps, []
        self.last_prior, self.letter_prior = self.letter_prior, self.dec.posterior.copy()
        self.last_symbol = sym
        if self.rates.on_commit(sym, self.letter_q, sym == BACKSPACE, position=len(before)):
            self.rates_log.writerow([f"{time.monotonic():.3f}", *[f"{v:.4f}" for v in self.rates.history[-1][1:]]])
            self.rates_f.flush()
        self.letter_q = []

    def send(self, phase, lit=None, t0=None, instruction="Clench if it’s there. Stay still if not.", label=None, **kw):
        self.link.state(self.dec.text, self.dec.posterior, lit, phase=phase, window_t0=t0,
                        window_dur=self.a.window if t0 else None, instruction=instruction,
                        stats=self.stats(), label=label, present=kw.pop("present", None) or self.present(), **kw)

    def handle_keys(self) -> set[str]:
        keys = set(self.link.keys())
        if "start" in keys:
            self.running = not self.running
        if "pause" in keys:
            self.running = False
        if "replay" in keys and self.last_letter:
            self.replay()
        return keys

    def wait(self, seconds, collect=False) -> bool:
        """Sleep while servicing keys; returns True if a manual gesture key was pressed."""
        end, got = time.monotonic() + seconds, False
        while time.monotonic() < end:
            keys = self.handle_keys()
            if collect and "gesture" in keys and not got:
                got = True
                self.link.event("gesture")
            time.sleep(0.01)
        return got

    # ---- intended symbol for the robot ----
    def intended(self) -> int | None:
        tgt = self.a.robot
        if tgt is None:
            return None
        if tgt.startswith(self.dec.text):
            return SYMBOLS.index(tgt[len(self.dec.text)]) if len(self.dec.text) < len(tgt) else None
        return BACKSPACE

    def choose(self):
        post = self.dec.posterior
        if self.a.strategy == "alpha50":
            return alphabetical_half(post > 1e-6, post)
        if self.a.strategy == "lm50":
            return choose_set(post, 0.5)
        return choose_set(post, self.q_star, self.channel, max_size=self.a.max_group)

    # ---- main loop ----
    def run(self):
        print("Panel keys: space start/pause, ? shortcuts, g gesture, r replay, p presentation, t theme, f full screen")
        if self.a.live:
            print("Detector:", "yours (data/me/models)" if self.det.personal
                  else "bundled demo, trained on the author. Run ./silent-speller setup to train your own.")
        while True:
            if not self.running:
                self.idle_until_start()
            self.t_start = self.t_start or time.monotonic()   # --autostart skips the idle screen
            if self.a.robot is not None and self.dec.text == self.a.robot:
                self.send("idle", instruction="Done.")
                print(f"typed: {self.dec.text!r}  questions {self.n_q}  commits {self.n_commits}  "
                      f"time {time.monotonic() - self.t_start:.0f}s")
                self.wait(3600)
            self.question()

    def motion_ok(self) -> bool:
        last = self.stream.latest_time()
        return last is not None and time.monotonic() - last < 0.5

    def wait_for_motion(self):
        while not self.motion_ok():
            self.send("paused", status="AirPods disconnected. Put both earbuds back in to continue.",
                      status_kind="warn")
            self.handle_keys(); time.sleep(0.2)

    def idle_until_start(self):
        word = "Clench" if self.a.live else "Press space"
        msg = f"{word} once to start." if self.n_q == 0 else f"Paused. {word} once to resume."
        last_check = 0.0
        while not self.running:
            if self.a.live and not self.motion_ok():
                self.wait_for_motion()
            note = None
            if self.a.live and not self.det.personal and self.n_q == 0:
                note = "Demo detector (not trained on you). Train yours with setup."
            self.send("idle", instruction=msg, status=note, status_kind="info" if note else None)
            self.handle_keys()
            now = time.monotonic()
            if self.a.live and now - last_check > 0.25:
                last_check = now
                t, x = self.stream.window(now - 2.2, now)
                p = self.det.prob(t, x, now - 1.6, now - 0.1)
                if p is not None and p > 0.9:
                    self.link.event("gesture")
                    self.running = True
                    time.sleep(1.0)  # let the start clench settle
            time.sleep(0.05)

    def question(self):
        if self.a.live:
            return self.question_live()
        lit = self.choose()
        q_mass = float(self.dec.posterior[lit].sum())
        self.cur_q = round(q_mass, 4)
        ig = float(self.channel.info_gain(q_mass))
        self.ig_sum += ig
        t0 = time.monotonic()
        self.send("asking", lit, t0)
        intended = self.intended()
        if self.a.robot is not None:
            self.wait(self.a.window)
            gest = bool(lit[intended])
            said_yes = bool(self.rng.random() < ((1 - self.m) if gest else self.f))
            if said_yes:
                self.link.event("gesture")
        else:
            said_yes = self.wait(self.a.window, collect=True)
        before = self.dec.text
        self.dec.update_hard(lit, said_yes, self.m, self.f)
        self.n_q += 1
        like_in, like_out = ((1 - self.m), self.f) if said_yes else (self.m, (1 - self.f))
        self.record_step(before, lit, said_yes, float(said_yes), like_in, like_out, False, ig)
        committed = ""
        self.send("thinking", lit)
        self.wait(self.a.gap)
        if self.dec.ready_to_commit():
            sym = self.dec.commit()
            self.n_commits += 1
            committed = SYMBOLS[sym]
            self.after_commit(sym, before)
            if sym == BACKSPACE:
                self.link.event("backspace", char=before[-1:] or "")
            else:
                self.link.event("commit", symbol=sym)
            self.send("thinking")
            self.wait(self.a.commit_pause)
        self.log.writerow([f"{t0:.3f}", before, self.n_q, "".join(SYMBOLS[i] for i in np.flatnonzero(lit)),
                           int(said_yes), "" if intended is None else SYMBOLS[intended],
                           " ".join(f"{p:.4f}" for p in self.dec.posterior), committed, self.dec.text])
        self.logf.flush()

    def question_live(self):
        """Ready (find your letter) -> response window -> detector -> soft Bayes update."""
        self.wait_for_motion()
        lit = self.choose()
        q_mass = float(self.dec.posterior[lit].sum())
        self.cur_q = round(q_mass, 4)
        self.send("ready", lit, instruction="Look for your letter.")
        self.wait(self.a.ready)
        if not self.running:
            return
        t0 = time.monotonic()
        self.send("asking", lit, t0)
        self.wait(self.a.window + 0.12)  # small margin for the last samples to arrive
        t1 = t0 + self.a.window
        t, x = self.stream.window(t0 - 1.2, t1 + 0.1)
        p = self.det.prob(t, x, t0, t1)
        if p is None:  # dropout: ask again once motion is back
            return
        ig = float(self.channel.info_gain(q_mass))
        self.ig_sum += ig
        if p >= 0.5:
            self.link.event("gesture")
        before = self.dec.text
        yes = p >= 0.5
        if self.a.evidence == "hard":
            m, f = self.rates.m, self.rates.f
            self.dec.update_hard(lit, yes, m, f)
            like_in, like_out = ((1 - m), f) if yes else (m, (1 - f))
            soft = False
        else:
            self.dec.update_soft(lit, p, clip=self.a.evidence_clip)
            pc = float(np.clip(p, self.a.evidence_clip, 1 - self.a.evidence_clip))
            like_in, like_out, soft = pc, 1 - pc, True
        self.n_q += 1
        self.record_step(before, lit, yes, p, like_in, like_out, soft, ig)
        committed = ""
        self.send("thinking", lit)
        self.wait(self.a.gap)
        if self.dec.ready_to_commit():
            sym = self.dec.commit()
            self.n_commits += 1
            committed = SYMBOLS[sym]
            self.after_commit(sym, before)
            if sym == BACKSPACE:
                self.link.event("backspace", char=before[-1:] or "")
            else:
                self.link.event("commit", symbol=sym)
            self.send("thinking")
            self.wait(self.a.commit_pause)
        self.log.writerow([f"{t0:.3f}", before, self.n_q, "".join(SYMBOLS[i] for i in np.flatnonzero(lit)),
                           f"{p:.4f}", "", " ".join(f"{v:.4f}" for v in self.dec.posterior), committed, self.dec.text])
        self.logf.flush()

    def replay(self, speed=0.5):
        """Slow replay of the last committed letter at 0.5x: the prior, then each gesture's Bayes update."""
        text_now = self.dec.text
        steps, prior, sym = self.last_letter, self.last_prior, self.last_symbol
        first_text = steps[0]["text"]
        label = f"Replay at {speed:g}× speed"

        def show(post, lit, phase, instruction, upto, q=None, **kw):
            self.link.state(first_text, post, lit, phase=phase, label=label, stats=self.stats(),
                            instruction=instruction,
                            present=self.present(steps, prior, done=sym if upto == len(steps) else None, upto=upto,
                                                 q=q, text=first_text), **kw)

        show(prior, None, "thinking", "Prior from the language model.", 0, q=-1.0)  # no question yet
        time.sleep(1.5 / speed)
        post = prior
        for i, s in enumerate(steps, 1):
            t0 = time.monotonic()
            show(post, s["lit"], "asking", f"Gesture {i}: is the letter lit?", i - 1, q=s.get("q"),
                 window_t0=t0, window_dur=self.a.window / speed)
            time.sleep(self.a.window / speed)
            if s["yes"]:
                self.link.event("gesture")
            post = s["post"]
            show(post, s["lit"], "thinking",
                 f"Gesture {i}: {'clench' if s['yes'] else 'still'}. Bayes’ rule reweights every letter.", i, q=s.get("q"))
            time.sleep(1.6 / speed)
        self.link.state(text_now, self.dec.posterior, None, phase="thinking", stats=self.stats(),
                        instruction="Clench if it’s there. Stay still if not.", present=self.present())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", type=str, default=None, help="phrase for the simulated typist")
    ap.add_argument("--manual", action="store_true", help="press g on the panel to gesture")
    ap.add_argument("--live", action="store_true", help="AirPods + trained detector")
    ap.add_argument("--gesture", default="clench")
    ap.add_argument("--max-group", type=int, default=7, help="most letters shown in the question row")
    ap.add_argument("--evidence", choices=["soft", "hard"], default="soft",
                    help="soft: calibrated detector probability; hard: yes/no with live-learned Beta error rates")
    ap.add_argument("--evidence-clip", type=float, default=0.08,
                    help="no single answer counts as more certain than 1-clip (limits damage from false alarms)")
    ap.add_argument("--ready", type=float, default=1.0, help="find-your-letter time before each window (live)")
    ap.add_argument("--strategy", choices=["alpha50", "lm50", "lmq"], default="lmq")
    ap.add_argument("--m", type=float, default=0.15)
    ap.add_argument("--f", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--window", type=float, default=1.25)
    ap.add_argument("--gap", type=float, default=0.5)
    ap.add_argument("--commit-pause", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--autostart", action="store_true")
    a = ap.parse_args()
    if a.manual:
        a.m, a.f = 0.05, 0.05
    if a.robot is None and not a.manual and not a.live:
        ap.error("choose --live, --robot PHRASE, or --manual")
    Session(a).run()


if __name__ == "__main__":
    main()
