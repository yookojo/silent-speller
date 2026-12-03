"""Canned UI states built from the REAL decoder, for design critique and screenshots.

    .venv/bin/python -m speller.ui_states            # writes design/states.json, renders PNGs
"""
from __future__ import annotations

import json
import pathlib
import subprocess

import numpy as np

from speller.decoder import Decoder, SYMBOLS
from speller.lm import load_lm
from speller.picker import Channel, choose_set

ROOT = pathlib.Path(__file__).resolve().parents[1]
M, F = 0.15, 0.05


def base(text, post, lit=None, **kw):
    d = dict(text=text, post=[float(p) for p in post],
             lit=[bool(x) for x in (lit if lit is not None else np.zeros(28, bool))],
             phase="idle", instruction="Clench if it’s there. Stay still if not.")
    d.update(kw)
    return d


def build() -> list[dict]:
    lm = load_lm()
    ch = Channel.hard(M, F)
    q = ch.q_star()[0]
    dec = Decoder(lm, tau=0.95)
    out = []

    def add(name, state, presentation=False, freeze=None):
        for theme in ("frost", "night"):
            out.append(dict(name=f"{theme}-{name}", theme=theme, presentation=presentation,
                            state=state, freeze=freeze or {}))

    # idle
    dec.text = ""; dec.reset_symbol()
    add("1-idle", base("", dec.posterior, instruction="Clench once to start."))

    # asking: "good mor" -> after one "yes" answer, next question in flight
    dec.text = "good mor"; dec.reset_symbol()
    s1 = choose_set(dec.posterior, q, ch, max_size=7)
    dec.update_hard(s1, True, M, F)
    post = dec.posterior
    s2 = choose_set(post, q, ch, max_size=7)
    add("2-asking", base(dec.text, post, s2, phase="asking"), freeze=dict(progress=0.62))

    # gesture detected (pulse), window full
    add("3-gesture", base(dec.text, post, s2, phase="asking"), freeze=dict(progress=1.0, pulse=1.0))

    # commit: 'n' glides into the text (mid-flight), then lands with the commit flash
    dec.update_hard(s2, True, M, F)
    sym = int(np.argmax(dec.posterior))
    dec.commit()
    add("4-commit-glide", base(dec.text, dec.posterior, phase="thinking"),
        freeze=dict(flyer_symbol=sym, flyer_t=0.55, progress=0))
    add("5-commit-landed", base(dec.text, dec.posterior, phase="thinking"), freeze=dict(flash=0.9))

    # backspace: a wrong 'x' slides out tinted Undo
    add("6-backspace", base("good morx"[:-1], Decoder(lm, text="good mor").posterior),
        freeze=dict(ghost="x", ghost_t=0.2))

    # disconnected
    add("7-disconnected", base(dec.text, dec.posterior, phase="paused",
                               status="AirPods disconnected. Put both earbuds back in to continue.",
                               status_kind="warn"))

    # presentation mode with live stats
    dec.text = "good mornin"; dec.reset_symbol()
    s = choose_set(dec.posterior, q, ch, max_size=7)
    stats = dict(bits_per_gesture=0.48, chars_per_min=5.9, bits_needed=2.30,
                 gestures_per_letter=round(2.30 / 0.48, 1))
    add("8-presentation", base(dec.text, dec.posterior, s, phase="asking", stats=stats), presentation=True,
        freeze=dict(progress=0.35))
    # presentation mode, driven by a real (simulated-clock) robot session
    typing, replay = capture_session()
    mid = [m for m in typing if m["phase"] == "asking" and m["present"]["done"] is None
           and len(m["present"]["answers"]) >= 3]
    yes = [m for m in typing if m["phase"] == "thinking" and m["present"]["update"]
           and m["present"]["update"]["yes"] and m["present"]["done"] is None and len(m["present"]["answers"]) >= 2]
    done = [m for m in typing if m["present"]["done"] is not None and len(m["present"]["answers"]) >= 4]
    add("8-presentation", mid[-1], presentation=True, freeze=dict(progress=0.55))
    add("8b-present-clench", yes[-1], presentation=True, freeze=dict(pulse=0.6))
    add("8c-present-chosen", done[-1], presentation=True)
    rp = [m for m in replay if m.get("label") and m["phase"] == "thinking" and m["present"]["update"]]
    add("9-replay", rp[len(rp) // 2], presentation=True)
    add("9b-replay-prior", replay[0], presentation=True)
    return out


def capture_session(phrase="good morning", stop_at="good morni", seed=3):
    """Run the real robot session headless on a simulated clock and keep its panel messages.
    Returns (states while typing, states from a slow replay of the last letter)."""
    import argparse, types
    from speller import app
    clock = [1000.0]
    fake = types.SimpleNamespace(monotonic=lambda: clock[0], strftime=__import__("time").strftime,
                                 sleep=lambda s: clock.__setitem__(0, clock[0] + s))
    app.time = fake
    sent = []
    app.PanelLink._send = lambda self, o: sent.append(o)
    app.PanelLink.keys = lambda self: []
    app.Session.wait = lambda self, seconds, collect=False: (clock.__setitem__(0, clock[0] + seconds), False)[1]
    a = argparse.Namespace(robot=phrase, manual=False, live=False, gesture="clench", max_group=7, evidence="soft",
                           evidence_clip=.08, ready=1.0, strategy="lmq", m=M, f=F, tau=0.9, eps=.02, window=1.25,
                           gap=.5, commit_pause=.6, seed=seed, autostart=True)
    S = app.Session(a)
    S.link._in.close()
    import csv, io, os   # design captures are not typing sessions: keep them out of data/typing
    for f in (S.logf, S.rates_f):
        f.close(); os.remove(f.name)
    S.logf = S.rates_f = io.StringIO()
    S.log, S.rates_log = csv.writer(S.logf), csv.writer(S.rates_f)
    S.t_start = clock[0]
    import time as _t
    t0 = _t.time()
    while S.pred is None and _t.time() - t0 < 60:   # the prediction runs in a thread at startup
        _t.sleep(0.05)
    letters = []   # every committed letter, so the replay can show the one that took the most gestures
    orig = S.after_commit
    def keep(sym, before):
        letters.append((list(S.letter_steps), S.letter_prior.copy(), sym))
        orig(sym, before)
    S.after_commit = keep
    while not S.dec.text.startswith(stop_at):
        S.question()
    typing = [m for m in sent if m.get("type") == "state"]
    sent.clear()
    S.last_letter, S.last_prior, S.last_symbol = max(letters, key=lambda x: len(x[0]))
    S.replay()
    replay = [m for m in sent if m.get("type") == "state"]
    for m in typing + replay:
        m.pop("type", None)
    return typing, replay


def main():
    states = build()
    path = ROOT / "design" / "states.json"
    path.write_text(json.dumps(states))
    exe = ROOT / "panel" / "build" / "Panel.app" / "Contents" / "MacOS" / "Panel"
    outdir = ROOT / "design" / "shots"
    for theme in ("frost", "night"):
        sub = [s for s in states if s["theme"] == theme]
        p = ROOT / "design" / f"states-{theme}.json"
        p.write_text(json.dumps(sub))
        subprocess.run([str(exe), "--render", str(p), str(outdir),
                        str(ROOT / "design" / f"wallpaper-{theme}.png")], check=True)


if __name__ == "__main__":
    main()
