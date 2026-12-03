"""First-run setup: record your own clenches, train your own detector, see how good it is.

The bundled detector in data/models/ was trained on one person (the author). Jaw clenches look
different on every head, so the speller works best on a detector trained on you. This script:

  1. checks the language model and the AirPods motion stream,
  2. runs a guided recording on the panel (clench vs. rest, where "rest" includes turning,
     nodding, talking and looking around, so the detector learns what NOT to count),
  3. trains a logistic-regression detector on your recordings only (cross-fitted Platt scaling),
  4. measures it on held-out windows and predicts your typing speed with the north-star equation
         questions per letter ~ (bits needed per letter) / (bits per answer),
  5. saves everything under data/me/ (git-ignored), where the speller picks it up automatically.

Run it again any time to add another round; every round you have recorded is used.

    ./silent-speller setup                 # usual way (opens the panel for you)
    .venv/bin/python -m speller.setup --trials 60
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from speller.live import USER, USER_SESSIONS, sessions_for, train
from speller.picker import Channel

ROOT = pathlib.Path(__file__).resolve().parents[1]
REST_MIX = "still,turn,nod,talk,look"


def ensure_language_model() -> float:
    """Build the training text if this is a fresh clone; return the LM's bits per letter."""
    corpus = ROOT / "data" / "corpus"
    if not (corpus / "train.txt").exists():
        print("Preparing the language model text (first run only)...")
        from speller.lm import prepare
        prepare()
    from speller.lm import load_lm
    load_lm()   # builds and caches the model on first use
    try:
        return float(json.loads((ROOT / "data" / "models" / "lm.json").read_text())["interpolated"]["dev"])
    except Exception:
        return 2.30


def summarize(model: dict, bits_needed: float) -> dict:
    """Held-out quality of a freshly trained detector, in the terms the speller uses."""
    c = model["counts"]
    n = c["hits"] + c["misses"] + c["false_alarms"] + c["correct_rejections"]
    acc = (c["hits"] + c["correct_rejections"]) / max(n, 1)
    ch = Channel.from_scores(np.array(model["p_rest_oof"]), np.array(model["p_gesture_oof"]), bins=5)
    q_star, capacity = ch.q_star()
    per_letter = bits_needed / capacity if capacity > 0 else float("inf")
    return dict(windows=n, accuracy=acc, miss_rate=model["miss_rate"], false_alarm_rate=model["false_alarm_rate"],
                bits_per_answer=capacity, q_star=q_star, bits_needed=bits_needed,
                predicted_questions_per_letter=per_letter,
                sessions=model["sessions"], trained=time.strftime("%Y-%m-%d %H:%M:%S"))


def verdict(s: dict) -> tuple[str, str]:
    """Short headline + advice for the panel, from held-out accuracy."""
    if s["accuracy"] >= 0.88:
        return "Ready", "Press space to start typing."
    if s["accuracy"] >= 0.78:
        return "Usable", "One more round (./silent-speller setup) will make it smoother."
    return "One more round", "Clench a bit firmer, then run ./silent-speller setup again."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=60, help="windows to record this round (half clench, half rest)")
    ap.add_argument("--window", type=float, default=1.25, help="seconds per answer window (match the speller)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--skip-record", action="store_true", help="only retrain on what you have already recorded")
    a = ap.parse_args()

    bits_needed = ensure_language_model()
    USER_SESSIONS.mkdir(parents=True, exist_ok=True)

    if not a.skip_record:
        from speller.record import Recorder
        rec_args = argparse.Namespace(
            gesture="clench", trials=a.trials, window=a.window, ready=1.0, gap=0.4,
            break_every=20, break_len=10, intro_len=8, rest_variants=REST_MIX, tag="me",
            seed=a.seed if a.seed is not None else int(time.time()) % 100000, out=str(USER_SESSIONS))
        r = Recorder(rec_args)
        rounds = len(sessions_for("clench", USER_SESSIONS))
        r.wait_for_motion(0)
        r.wait_for_space("clench")
        print(f"Recording round {rounds + 1}: {a.trials} windows, about {a.trials * (a.window + 1.4) / 60 + 1:.0f} min.")
        r.run_one("clench", intro=False)
        r.show("Training", "rest", False, a.trials, instruction="Training your detector. This takes a few seconds.")
    else:
        r = None

    model = train("clench", W=a.window, personal=True)
    s = summarize(model, bits_needed)
    (USER / "profile.json").write_text(json.dumps(s, indent=2))

    head, advice = verdict(s)
    stats = f"{s['bits_per_answer']:.2f} bits per answer · about {s['predicted_questions_per_letter']:.1f} questions per letter"
    print(f"\n{head}: {s['accuracy']:.0%} accurate on held-out windows · {stats}\n"
          f"  miss rate {s['miss_rate']:.1%}, false alarm rate {s['false_alarm_rate']:.1%}, "
          f"{s['windows']} windows from {len(s['sessions'])} round(s)\n  {advice}\n"
          f"Saved data/me/models/clench_lr.json and data/me/profile.json")
    if r is not None:
        r.link.keys()
        for _ in range(int(120 / 0.05)):   # show the result until space (or two minutes)
            r.link.state("", np.full(28, 1 / 28), None, phase="idle", instruction=f"{stats}. {advice}",
                         mode="record", cue=head, cue_kind="gesture" if head == "Ready" else "rest", cue_active=True,
                         cue_sub=f"{s['accuracy']:.0%} accurate on answers it never trained on",
                         count=0, total=0)
            if "start" in r.link.keys():
                break
            time.sleep(0.05)
        r.stream.stop()


if __name__ == "__main__":
    main()
