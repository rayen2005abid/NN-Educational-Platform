# Advancement Report — updated 16 Dec 2026

Project: CNN educational platform, played as a game ("CNN Forge"). Submission **22 Jan 2027**, defense week of **25 Jan 2027**.
Forward plan: [`plan.md`](plan.md). How to run: [`README.md`](README.md).

> **Nothing is committed or pushed yet** (as requested: push later). All work is in the working tree.

---

## 1. Where we are

The from-scratch CNN engine, the training service, the quest game layer, the experiment runner and a 7-page Streamlit UI
now exist and work end to end. **63 backend tests pass** (gradient checks, shape rules, optimizers, API, quests, from-scratch guard)
and **10 UI smoke tests pass** (every page renders; a Lab training flow and a Quest flow were executed through the UI).

What is **not** done: running and writing up the graded experiments, the report, the demo script, and a visual
design review of the UI in a real browser (see §5).

| Phase (`plan.md`) | Status |
|---|---|
| 0 Stabilize base (env, hygiene) | 🟡 venv + pinned requirements + devcontainer + `.gitignore` done; legacy MLP code and committed `.pyc` files still in git (see §4) |
| 1 CNN engine + gradient checks | ✅ |
| 2 Optimizers + trainer | ✅ |
| 3 Data + API (jobs, live progress, stop) | ✅ |
| 4 UI core (dataset, builder, training) | ✅ |
| 5 Visualization + evaluation | ✅ (filters, feature/activation maps, tensor table, confusion matrix, predict) |
| 6 Experiments | 🟡 runner + export done; **the actual experiments A–D are not run yet** |
| 6b Gamification (kept, re-themed) | ✅ 7 quests, XP, ranks, stars, achievements, discoveries, leaderboard |
| 7 Report / demo / submit | ⬜ |

---

## 2. Requirement compliance matrix

✅ done and tested · 🟡 done, limited verification · ⬜ not started

| Requirement (objectives) | Status | Where / evidence |
|---|---|---|
| Load, preprocess, split train/val/test | ✅ | `imgdata/datasets.py`; stratified split test; images scaled to [0,1] |
| Generic input dims / #classes (no hard-coding) | ✅ | `test_nothing_is_hard_coded` (28×28×1/10, 16×16×3/4, 12×20×2/7, 9×9×4/2) |
| Conv: filters, kernel, stride, padding | ✅ | `cnn/layers/conv2d.py`; grad-checked for 7 stride/padding combos + non-square input |
| Max / Min / Avg pooling, window + stride | ✅ | `layers/pooling.py`; grad-checked incl. overlapping windows |
| Flatten, Global Average Pooling | ✅ | `layers/flatten.py` |
| Dense layers, Softmax output | ✅ | `layers/dense.py`, `activation.py` |
| Activations | ✅ | ReLU, LeakyReLU, Sigmoid, Tanh |
| Dimension compatibility check | ✅ | `analyze_architecture`; live in the UI with fix hints |
| Loss functions | ✅ | cross-entropy (fused with softmax) and MSE; fused vs full-Jacobian paths tested equal |
| Weight/bias initialisation | ✅ | He, Xavier, small-normal, zeros; seeded `Generator` (no global RNG) |
| Forward + backprop | ✅ | numerical gradient check on every layer and a full CNN (rel. error < 1e-5) |
| GD, Momentum, RMSprop, Adam | ✅ | `cnn/optimizers.py`; update rules tested against hand-computed values |
| Hyper-parameters | ✅ | lr, batch, epochs, seed, init, weight decay, β/ρ/ε/momentum |
| Visualize architecture, filters, feature/activation maps, tensor dims, params per layer | 🟡 | implemented and render-tested; not yet reviewed visually in a browser |
| Train / evaluate, learning curves, confusion matrix, predict new image | 🟡 | test-set + upload prediction; canvas drawing needs the optional `streamlit-drawable-canvas` |
| Modify, retrain, compare (accuracy, loss, convergence speed, overfitting, time) | 🟡 | experiment runner + comparison + CSV/MD export tested; **experiments themselves not executed yet** |
| From-scratch rule | ✅ | `test_from_scratch.py` fails on any ML-library import or NumPy conv shortcut in `cnn/` |
| Well-commented, modular code | ✅ | docstrings with the maths on every layer/optimizer |
| Report | ⬜ | |
| Demo | ⬜ | |

Measured on this machine (12 logical CPUs, NumPy 2.2): small CNN on 16×16 shapes ≈ 0.4 s/epoch (800 images); on a
3 000-image MNIST subset ≈ 3.3 s/epoch, reaching ~96 % validation accuracy after 3 epochs.
A 2-block CNN reaches ~92 % on noisy shapes versus ~73 % for a dense net, which is the story of Quests 1–2.

---

## 3. What was built

* **Engine** (`backend/cnn/`, NumPy only): layers with hand-written backward passes (im2col/col2im by slicing), losses,
  4 optimizers (+L2), initialisers, mini-batch trainer, shape/params/MACs/receptive-field analyser, numerical gradient checker.
* **Data** (`backend/imgdata/`): MNIST (downloaded + cached), generated `shapes` (gray) and `shapes_rgb` (3-channel), custom `.npz`.
* **Service** (`backend/api`, `jobs`, `server.py`): background training jobs with live progress and stop, run summaries
  (confusion matrix, per-class accuracy, convergence epoch, gap, time), inspection endpoints (filters, activations, mistakes,
  predict), gradient-check endpoint, convolution/pooling demo endpoints, sequential controlled experiments.
* **Game** (`backend/game`): 7 quests with stories, restricted toolboxes, tiered ⭐ objectives and gates judged server-side
  from real metrics; XP, 5 ranks, 10 achievements, 14 discoverable tools (+10 XP each), leaderboard, free mode. Progress
  persists per pilot name. Thresholds were calibrated by actually running reference solutions.
* **UI** (`ui/`): Forge Gate (login, quest map, achievements), Quests, Free Lab (builder + live dimension checker), Results &
  Predict, Inspector, Experiments (auto-summary + export), Codex (maths + interactive convolution/pooling lab).

---

## 4. Issues

### Fixed by the new engine (found in the legacy NN platform)
| # | Issue in legacy code | Resolution |
|---|---|---|
| 1 | Gradient divided by batch size twice (`core/losses.py:15`, `core/neural_net.py:92-101`) | Loss divides by N once; fused softmax-CE gives `(p−y)/N`; verified by gradient checks |
| 2 | Binary / 2-D only (hard-coded sigmoid, `input_size=2`) | Generic shapes + N-class softmax |
| 3 | Global `np.random.seed` in model, batcher, datasets, splitter | One seeded `numpy.random.Generator` per component |
| 4 | Silent value-clipping inside the optimizer | Removed |
| 5 | Full-train-set accuracy pass every epoch | Running batch metrics; final eval on ≤ 1000 train samples |
| 7 | `/train` blocked the event loop; Stop/progress could not work | Background job manager; polled progress; stop flag checked per batch |
| 8 | `/train/step` retrained from scratch each call | Endpoint removed |
| 9 | 60 s client timeout + retry relaunched whole training | Submit-then-poll API; no retry on POST |
| 10 | Unbounded memory (full weights as Python lists per epoch) | No per-epoch weight snapshots; max 60 jobs kept; arrays stay NumPy |
| 11 | Tracebacks leaked to clients; CORS `*` with credentials | Generic 500 message (details in server log); explicit origins, no credentials |
| 12 | Preview data ≠ training data | One dataset factory used by both |
| 13 | No cost limits | Estimated-time rejection (> 4 min), epochs ≤ 60, params ≤ 400k |
| 18 | Dev container never started the backend | Installs `requirements.txt`, launches both services |
| 19 | NumPy pin without wheels for the local Python | `numpy>=1.26,<2.3`; project venv on Python 3.12 |

### Still open
| # | Sev | Issue | Note |
|---|---|---|---|
| 20 | 🟡 | `__pycache__/*.pyc` are still tracked by git | Removing tracked files was blocked in this session; run `git rm -r --cached $(git ls-files \| grep __pycache__)` |
| 21 | 🟡 | Legacy MLP code (`backend/{core,analysis,progression,routers,storage,models,data}`, `main.py`, `frontend/`) still in the repo | Kept for reference, unused. Delete when the team agrees (recoverable from git history) |
| 22 | 🟡 | Jobs, runs and experiments live in memory: lost on server restart | Game progress **is** persisted (JSON). Acceptable for a demo |
| 23 | 🟡 | Pilot identity is a name, no password | Fine for a classroom game; anyone can open another pilot's profile by typing its name |
| 24 | 🟡 | UI never viewed in a real browser by the developer | Only automated render tests; layout/colour polish is unverified |
| 25 | 🟡 | `AppTest` cannot click inside the live-training loop faithfully; quest flow test accepts either outcome | Add a deterministic quest-clear test with a known-good recipe |
| 26 | 🟡 | Two concurrent training jobs max; timings of simultaneous runs are noisy | Experiments run sequentially for fair timing |
| 27 | 🟡 | MNIST uses a class-balanced subset (default 1.5–3 k train) | Full 60 k is possible but too slow for interactive demos |
| 28 | 🟡 | Environment: Python 3.14's experimental NumPy build crashes on import on this machine; a stray 3.14 process was left running at 100 % CPU by an earlier shell command and could not be stopped in-session | Use the venv (Python 3.12); the stray process (Task Manager → python.exe under `C:\Python314`) can be ended manually |

---

## 5. Next steps (priority order)

1. **Decide on git**: remove tracked `.pyc` + legacy MLP code, then commit and push (waiting for your go-ahead).
2. **Look at it in a browser** (`scripts/dev.ps1`) and tell me what feels off; polish visuals/copy.
3. **Run the graded experiments** A–D (`plan.md` §6) with 3 seeds each, export CSV/Markdown from the Experiments page.
4. **Write the report** (maths of conv/pool/softmax/backprop/optimizers, experiments, analysis) and **rehearse the demo**
   (script: gate → quest 2 → inspector → gradient check → experiment → results).
5. Extras if time: deterministic quest-clear UI test, optional canvas drawing, rival "duel" in the boss quest.

---

## 6. Changelog

- **16 Dec 2026** — Reviewed repo against `objectives.md`; created `plan.md` and `advancement.md`.
- **16 Dec 2026** — Decision: gamification is kept (re-themed for CNN).
- **16 Dec 2026** — Built CNN engine, data layer, job service, game layer, experiment runner and the 7-page UI; added
  63 backend tests and 10 UI smoke tests; rewrote README, requirements, dev container and launch scripts.
