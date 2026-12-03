"""Guided recording for the pilot (E0) and calibration (E1): the panel shows the cue, you follow it.

Each trial:  get ready (cue previewed, 1.0 s) -> do it while the line fills (W s) -> short gap.
Trials are a balanced, shuffled mix of gesture and rest (seed saved). Short automatic breaks.

Needs Ears.app streaming (AirPods in) and Panel.app open.
    .venv/bin/python -m speller.record --gesture clench --trials 40

Output: data/sessions/<gesture>-<YYYYmmdd-HHMMSS>/{motion.csv, events.csv, meta.json}
Times are host uptime seconds (same clock as the motion timestamps).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time

import numpy as np

from speller.stream import CHANNELS, MotionStream
from speller.ui_bridge import PanelLink

ROOT = pathlib.Path(__file__).resolve().parents[1]
CUES = {"clench": "Clench", "tap": "Tap teeth twice", "open": "Open mouth", "nod": "Nod", "release": "Clench"}
REST_VARIANTS = {  # rest = "no clench", while doing everyday things the detector must ignore
    "still": ("Rest", "Stay still while the line fills."),
    "turn": ("Turn your head", "Turn your head left or right. Don't clench."),
    "nod": ("Nod", "Nod your head a little. Don't clench."),
    "talk": ("Say a few words", "Say a few words out loud. Don't clench."),
    "look": ("Look around", "Glance around the room. Don't clench."),
}
HOWTO = {"clench": "Bite down firmly for half a second, then release.",
         "tap": "Tap your teeth together twice, quickly.",
         "open": "Open your mouth wide once, then close it.",
         "nod": "One small nod down and back up."}
UNIFORM = np.full(28, 1 / 28)


class Recorder:
    def __init__(self, a):
        self.a = a
        self.link = PanelLink()
        self.stream = MotionStream(maxlen=50 * 60 * 30).start()
        self.paused = False

    def show(self, cue="", kind="rest", active=False, count=0, t0=None, dur=None,
             instruction="", status=None):
        self.link.state("", UNIFORM, None, phase="asking" if t0 else "idle", window_t0=t0, window_dur=dur,
                        instruction=instruction, status=status, status_kind="warn" if status else None,
                        mode="record", cue=cue, cue_kind=kind, cue_active=active, count=count,
                        total=self.a.trials)

    def sleep(self, s):
        end = time.monotonic() + s
        skip = False
        while time.monotonic() < end:
            keys = self.link.keys()
            if "pause" in keys:
                self.paused = True
            if "start" in keys:
                if self.paused:
                    self.paused = False
                else:
                    skip = True
            time.sleep(0.01)
        return skip

    def motion_ok(self) -> bool:
        last = self.stream.latest_time()
        return last is not None and time.monotonic() - last < 0.5

    def wait_for_motion(self, count):
        while not self.motion_ok():
            self.show("Waiting", "rest", False, count,
                      status="No motion data. Click this panel, and check both AirPods are in.")
            time.sleep(0.25)

    def countdown(self, title, seconds, count):
        for k in range(seconds, 0, -1):
            self.show(title, "rest", False, count, instruction=f"Starting in {k}. Sit comfortably and face the screen.")
            if self.sleep(1.0):
                return

    def wait_for_space(self, gesture):
        cue = CUES.get(gesture, gesture.capitalize())
        self.link.keys()  # drop stale key presses
        while True:
            self.show(cue, "gesture", False, 0,
                      instruction=f"First: {HOWTO.get(gesture, cue)} Click here and press space when ready.")
            if "start" in self.link.keys():
                return
            time.sleep(0.05)

    def run_one(self, gesture: str, intro: bool = True):
        a = self.a
        a.gesture = gesture
        rng = np.random.default_rng(a.seed)
        n_g, n_r = a.trials // 2, a.trials - a.trials // 2
        variants = a.rest_variants.split(",")
        rest = [variants[k % len(variants)] for k in range(n_r)]
        labels = np.array(["gesture"] * n_g + ["rest"] * n_r)
        kinds = np.array([""] * n_g + rest, dtype=object)
        order = rng.permutation(len(labels))
        labels, kinds = labels[order], kinds[order]
        sid = f"{a.gesture}-{time.strftime('%Y%m%d-%H%M%S')}{('-' + a.tag) if a.tag else ''}"
        base = pathlib.Path(a.out) if getattr(a, "out", None) else ROOT / "data" / "sessions"
        out = base / sid
        out.mkdir(parents=True, exist_ok=True)
        cue = CUES.get(a.gesture, a.gesture.capitalize())
        events = []
        session_t0 = time.monotonic()

        self.wait_for_motion(0)
        if intro:
            for k in range(a.intro_len, 0, -1):
                self.show(cue, "gesture", False, 0,
                          instruction=f"Next: {HOWTO.get(gesture, cue)} Starting in {k} s (space to start now).")
                if self.sleep(1.0):
                    break
        self.countdown(cue, 3, 0)
        for i, (lab, variant) in enumerate(zip(labels, kinds), 1):
            while self.paused:
                self.show("Paused", "rest", False, i - 1, instruction="Press space on the panel to continue.")
                self.sleep(0.1)
            self.wait_for_motion(i - 1)
            kind = "gesture" if lab == "gesture" else "rest"
            if kind == "gesture":
                text, hint = cue, f"{cue} once while the line fills."
            else:
                text, hint = REST_VARIANTS.get(variant or "still", REST_VARIANTS["still"])
            # get ready: preview the cue
            self.show(text, kind, False, i - 1, instruction=hint)
            time.sleep(a.ready)
            # window: do it now
            t_start = time.monotonic()
            self.show(text, kind, True, i, t0=t_start, dur=a.window, instruction=hint)
            time.sleep(a.window)
            t_end = time.monotonic()
            tt, _ = self.stream.window(t_start, t_end)
            expected = a.window * 50
            valid = len(tt) >= 0.8 * expected
            events.append(dict(take_id=i, label=lab, variant=variant or "", t_start=round(t_start, 6), t_end=round(t_end, 6),
                               session_id=sid, n_samples=len(tt), valid=int(valid)))
            self.show("", "rest", False, i, instruction=hint)
            time.sleep(a.gap)
            if a.break_every and i % a.break_every == 0 and i < a.trials:
                for k in range(a.break_len, 0, -1):
                    self.show("Break", "rest", False, i,
                              instruction=f"Relax, move around if you like. Next block in {k} s (space to skip).")
                    if self.sleep(1.0):
                        break
                self.countdown(cue, 2, i)
        self.show("Saved", "rest", False, a.trials, instruction="Saved. Relax for a moment.")

        # save motion for the whole session (+1 s margin each side)
        t, x = self.stream.window(session_t0 - 1, time.monotonic() + 1)
        with open(out / "motion.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t"] + CHANNELS + ["sensor_location"])
            for ti, row in zip(t, x):
                w.writerow([f"{ti:.6f}"] + [f"{v:.6f}" for v in row] + [self.stream.loc])
        with open(out / "events.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(events[0]))
            w.writeheader(); w.writerows(events)
        dt = np.diff(t)
        meta = dict(session_id=sid, gesture=a.gesture, cue=cue, trials=a.trials, seed=a.seed,
                    window=a.window, ready=a.ready, gap=a.gap, sample_rate_hz=float(1 / np.median(dt)) if len(dt) else None,
                    sensor_location=self.stream.loc, connection_events=self.stream.events,
                    started=time.strftime("%Y-%m-%d %H:%M:%S"), invalid_trials=sum(1 - e["valid"] for e in events))
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"saved {out}  ({len(t)} samples, {meta['invalid_trials']} invalid trials)")
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gesture", default=None, help="one gesture: clench | tap | open | nod")
    ap.add_argument("--gestures", default="clench,tap,open", help="comma list, recorded back to back")
    ap.add_argument("--intro-len", type=int, default=8)
    ap.add_argument("--between", type=int, default=30, help="break between gestures (s)")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--window", type=float, default=1.5)
    ap.add_argument("--ready", type=float, default=1.0)
    ap.add_argument("--gap", type=float, default=0.4)
    ap.add_argument("--break-every", type=int, default=20)
    ap.add_argument("--break-len", type=int, default=10)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--rest-variants", default="still", help="comma list from: still,turn,nod,talk,look")
    ap.add_argument("--tag", default="", help="suffix for the session name, e.g. 'real'")
    ap.add_argument("--out", default=None, help="folder for sessions (default data/sessions)")
    a = ap.parse_args()
    if a.seed is None:
        a.seed = int(time.time()) % 100000
    gestures = [a.gesture] if a.gesture else a.gestures.split(",")
    r = Recorder(a)
    r.wait_for_motion(0)
    r.wait_for_space(gestures[0])
    for j, g in enumerate(gestures):
        r.run_one(g, intro=j > 0)
        if j < len(gestures) - 1:
            for k in range(a.between, 0, -1):
                r.show("Break", "rest", False, a.trials,
                       instruction=f"Nice. Next up: {CUES.get(gestures[j + 1])}. Starting in {k} s (space to skip).")
                if r.sleep(1.0):
                    break
    r.show("Done", "rest", False, a.trials, instruction="All recordings saved. You can take the AirPods out.")
    r.stream.stop()


if __name__ == "__main__":
    main()
