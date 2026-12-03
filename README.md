# Silent Speller

**Type with your jaw.** No hands, no voice, no camera, just AirPods and a Mac.

**[Try it in your browser →](https://nesu.dev/silent-speller/)** Your spacebar stands in for the jaw.

<p align="center">
  <img src="docs/demo.gif" width="520" alt="Silent Speller typing the word hello, one yes/no question at a time">
  <br><sub>The real app typing "hello". The answers come from a simulated typist with the demo detector's measured error rates. About 2× speed.</sub>
</p>

Silent Speller asks one yes/no question at a time: *is your next letter in the highlighted group?*

- **Yes:** clench your jaw once.
- **No:** stay still.

The motion sensors inside your AirPods pick up the clench. A Bayesian decoder combines each answer with an English language model until it's sure which letter you meant, and then types it. It usually takes three to five questions per letter.

Before you type, it trains a small detector on **your** jaw, so it works for you and not just for the person who built it.

---

## Get started

**You need:**
- A Mac running macOS 14 or newer (Apple silicon recommended).
- AirPods with head tracking (tested on AirPods Pro 2).
- Python 3.10+ (the only dependency is numpy).
- The Xcode Command Line Tools: `xcode-select --install`. Full Xcode isn't needed.

```bash
git clone https://github.com/yookojo/silent-speller.git
cd silent-speller
./silent-speller
```

The first run sets everything up:
1. creates a Python environment and installs the dependencies,
2. builds the panel app (about 30 s),
3. prepares the language model,
4. trains a detector on you (about 4 minutes),
5. starts the speller.

After that, `./silent-speller` opens straight to typing.

**Before your first run:**
- Set your AirPods as the Mac's **sound output**. macOS only shares motion from the active headphones.
- Turn off **Head Gestures** in your AirPods settings, so a nod doesn't answer a call.
- If macOS asks the panel for motion access, allow it.

---

## Training on you

Every jaw is different. The first run records a short session and fits a detector to it.

<p align="center">
  <img src="docs/frost-s1-setup-start.png" width="32%" alt="Setup: get ready to clench">
  <img src="docs/frost-s2-setup-rest.png" width="32%" alt="Setup: turn your head, don't clench">
  <img src="docs/frost-s3-setup-done.png" width="32%" alt="Setup result: Ready, 90% accurate">
</p>

1. **Record (about 4 minutes).** You'll see 60 short prompts:
   - Half say **Clench**.
   - The other half ask you *not* to clench while you sit still, turn your head, nod, talk or look around. That way it learns what not to count.
2. **Train.** A detector is fit to your recordings in a few seconds.
3. **Score.** It's tested on prompts it didn't train on. You get its accuracy and an estimate of how many questions each letter will take.

| Result | Meaning |
|---|---|
| **Ready** (88%+ accurate) | Start typing. |
| **Usable** (78–88%) | Works. One more round will make it smoother. |
| **One more round** (below 78%) | Clench a little firmer and run `./silent-speller setup` again. |

Your recordings and detector are saved in `data/me/` on your Mac. That folder is git-ignored, so it never leaves your machine. Run `./silent-speller setup` any time to add a round, and every round you've recorded is used.

Until you train, the app uses a demo detector trained on the author, and it tells you so:

<p align="center"><img src="docs/frost-s4-demo-notice.png" width="440" alt="Idle screen noting the demo detector is in use"></p>

**Tips:**
- Clench quickly and firmly, then let go. Don't hold it.
- Keep your head natural while typing; the detector has learned to ignore normal movement.
- Two rounds of training beat one.

---

## Typing

1. Press **Space** to start.
2. A group of letters lights up. If your next letter is in it, **clench** before the countdown ends. Otherwise stay still.
3. Once the speller is 90% sure of a letter, it types it.
4. Made a mistake? **⌫** is in the grid like any other letter. It gets easier to pick right after an uncertain letter.
5. Done? Press **C** to copy what you typed, then paste it anywhere with ⌘V.

<p align="center"><img src="docs/frost-3-gesture.png" width="520" alt="A clench registering during the countdown"></p>

### Keyboard shortcuts

Press **?** in the app at any time.

<p align="center">
  <img src="docs/frost-0-shortcuts.png" width="49%" alt="Shortcut sheet, light theme">
  <img src="docs/night-0-shortcuts.png" width="49%" alt="Shortcut sheet, dark theme">
</p>

| Key | Action |
|---|---|
| `Space` | Start / pause |
| `Esc` | Pause |
| `C` | Copy typed text |
| `G` | Clench with the keyboard (practice mode) |
| `P` | Show the probability |
| `R` | Replay the last letter slowly |
| `F` | Full screen |
| `T` | Light / dark theme |
| `I` | Big typed text |
| `?` | Show / hide shortcuts |
| `Q` | Quit |

### See the math

Press **P** to watch the decoder think:
- how sure it is about each letter,
- how much uncertainty is left,
- how much each answer moved things.

Press **R** to replay the last letter one answer at a time.

<p align="center">
  <img src="docs/frost-8-presentation.png" width="49%" alt="Probability view">
  <img src="docs/frost-9-replay.png" width="49%" alt="Slow replay">
</p>

---

## Commands

| Command | What it does |
|---|---|
| `./silent-speller` | First run: set up and train. After that: type. |
| `./silent-speller setup` | Record another round and retrain your detector. |
| `./silent-speller type` | Type with your AirPods. |
| `./silent-speller present` | Type with the probability view on. |
| `./silent-speller practice` | No AirPods needed. Press `G` to clench. |
| `./silent-speller demo "hello world"` | Watch a simulated typist spell a phrase. |
| `./silent-speller doctor` | Check that everything is installed and connected. |
| `./silent-speller install` | Only install (Python environment, panel app, language model). |

---

## How it works

```mermaid
flowchart LR
    A["AirPods motion<br/>(~50 Hz)"] --> B["Panel app<br/>(Swift)"]
    B -->|motion| C["Detector<br/>P(clench)"]
    C --> D["Bayesian decoder<br/>belief in each letter"]
    E["Language model<br/>what letter comes next"] --> D
    D --> F["Question picker<br/>most informative group"]
    F -->|next group| B
    D -->|"≥ 90% sure"| G["Typed text"]
```

- **Panel** (`panel/`, Swift): reads AirPods motion through Apple's `CMHeadphoneMotionManager` and draws the interface.
- **Detector** (`speller/detector.py`, `features.py`): turns each 1.25 s answer window into a calibrated probability that you clenched. It uses logistic regression on motion features.
- **Language model** (`speller/lm.py`): a character 6-gram model trained on public-domain books. It knows that "q" is almost always followed by "u".
- **Decoder** (`speller/decoder.py`): keeps a probability for each of the 28 symbols (a–z, space and ⌫). It updates them with Bayes' rule after every answer and types a letter once it passes 90%.
- **Question picker** (`speller/picker.py`): chooses the group of letters (up to 7) whose answer is expected to tell it the most.
- **Error tracking** (`speller/errors.py`): learns your miss and false-alarm rates while you type.

The probability code is written from scratch in numpy. Python and the panel talk over localhost UDP on ports 9110 and 9111.

```
silent-speller      launcher
speller/            the speller (Python)
panel/              the macOS panel (Swift)
sim/                simulated typist used by demo mode
data/models/        demo detector + language-model settings
data/corpus/raw/    public-domain books for the language model
data/phrases/       phrases kept out of language-model training
data/me/            your recordings and detector (created by setup, git-ignored)
```

---

## Results

Questions per letter ≈ bits needed per letter (language model) ÷ bits delivered per answer (detector). That estimate predicts typing speed before any live typing, and the live test checks it.

| Measurement | Value |
|---|---|
| Language model, held-out phrases | 2.30 bits per letter (guessing blind: 4.75) |
| Detector, new sitting with head turns, nods and talking | misses 9.3%, false alarms 7.2% |
| Information per answer | 0.65 bits (perfect switch: 1) |
| Predicted questions per letter | 2.30 ÷ 0.65 ≈ **3.5** |
| **Measured questions per letter, live** | **2.9** (95% bootstrap CI 1.8–4.2) |
| Live phrase | "i love probability", 19 characters, 55 questions, no errors |
| Live speed | about 6.7 correct characters per minute |
| Simulated speed with real detector noise | 5.8 correct characters per minute |

<p align="center"><img src="docs/figures/budget.png" width="640" alt="Questions per letter against bits per answer, with the prediction and the live measurement"></p>

The live result lands inside the predicted range.

<p align="center"><img src="docs/figures/live_trace.png" width="720" alt="Probability of the intended letter after each answer during the live phrase"></p>

The live phrase, answer by answer: the probability of the letter being typed, until it passes 90%.

<p align="center">
  <img src="docs/figures/lm_orders.png" width="49%" alt="Language model bits per letter by n-gram order">
  <img src="docs/figures/info_gain.png" width="49%" alt="Information per answer against the share of probability highlighted">
</p>

Left: bits needed per letter by how many previous letters the language model uses. Right: information per answer against the share of probability in the highlighted group, for a perfect switch and for the measured detector (using its confidence, and yes/no only).

<p align="center"><img src="docs/figures/bayes_update.png" width="720" alt="One Bayes update after the context good mor"></p>

One answer after "good mor": a clench with detector probability 0.80 raises **e** from 68% to 90%, and it gets typed.

One person and one short live phrase, so the interval is wide. This checks the prediction; it isn't a user study.

---

## Limitations

- **macOS only.** Apple exposes AirPods motion only to native Apple apps, so browsers and Windows can't read it.
- **Slow.** It types a few characters per minute. It's built for silent, hands-free situations, not for speed.
- **Tested on one person.** Training on you helps, but results will vary.

---

## Credits

- Built for Stanford CS109 (Probability for Computer Scientists), Fall 2026.
- Inspired by **Nomon**: T. Broderick and D. J. C. MacKay, ["Fast and Flexible Selection with a Single Switch,"](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0007481) *PLoS ONE*, 2009.
- Font: Atkinson Hyperlegible Next, SIL Open Font License 1.1 (`panel/Resources/OFL.txt`).
- Language-model text: public-domain books from [Project Gutenberg](https://www.gutenberg.org/).
- Phrase set: [MacKenzie & Soukoreff (2003)](https://www.yorku.ca/mack/chi03b.html). These phrases are kept out of the language model's training text.
- License: [MIT](LICENSE).
