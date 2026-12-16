# Implementation Plan — CNN Educational Platform (DL project)

Deadline: **22 Jan 2027** (submission on Google Classroom). Defense: **week of 25 Jan 2027**.
Written: 16 Dec 2026, so about 5 weeks remain. Current status and known issues are in [`advancement.md`](advancement.md).

---

## 0. Status snapshot (16 Dec 2026): see `advancement.md` for the detail

Phases 1–5 and 6b are implemented and tested; Phase 6 has the runner but the experiments are not executed; Phase 7 is open.
Deviations from the layout in §3 (the code is the source of truth): data lives in `backend/imgdata/` (the old `backend/data/`
still holds legacy code), jobs in `backend/jobs/`, game logic in `backend/game/`, experiments in `backend/experiments/`,
HTTP routes in `backend/api/` (entry `backend/server.py`), and the UI is the new `ui/` folder (`frontend/` is legacy).
Gamification is **kept** and already built (7 quests; §2a table was refined, see `backend/game/levels.py`).

---

## 1. Goal (from `objectives.md`)

An interactive platform where a user can **design, configure, train and visualize a CNN written entirely from scratch in NumPy**.
It must be generic: input height, width and channels, and the number of classes, are inferred from the dataset. MNIST is only the first test dataset.

Hard constraints:
- No predefined CNN layers, conv/pool ops, optimizers or autodiff. NumPy for basic math only.
- Implement conv, max/min/avg pooling, activations, flatten, GAP, dense, softmax, losses, initialization, forward and backward passes, and GD, Momentum, RMSprop and Adam.
- Dimension compatibility must be checked between layers.
- Compare experiments, changing one factor at a time.

Note: `objectives.md` has lost some words, probably from formatting. Examples are the pooling list, the activation list, the optimizer list and "source code must be ___" (likely "original / well commented"). The plan assumes the standard reading: Max/Min/Avg pooling, ReLU/Sigmoid/Tanh/(Leaky)ReLU, GD/Momentum/RMSprop/Adam. Please check the original PDF.

---

## 2. What we reuse from the NN platform, and what we rewrite

The NN platform ("Neural Forge") is a FastAPI + Streamlit MLP trainer (2D inputs, binary output, SGD+momentum). Its **engine cannot be reused for a CNN**. Its **structure, UI shell and patterns** can.

| Keep (adapt) | Why | Rewrite / replace |
|---|---|---|
| Two-tier layout: `backend/` (FastAPI, pure NumPy) + `frontend/` (Streamlit, Plotly) | Already deployed and understood; the team knows it | `core/neural_net.py` (MLP, 2-input, sigmoid output) becomes a **layer-graph `Sequential` model** |
| Router, schemas and responses layering, `/api/v1` prefix, Swagger docs | Clean separation | `core/losses.py` gets true **Softmax + categorical CE** wired into backprop (the function exists but is unused) |
| `activations.py` (value + derivative pattern) | Extend it with LeakyReLU and Softmax | `core/optimizer.py` (SGD+momentum only) becomes **GD / Momentum / RMSprop / Adam** with a common interface |
| `Trainer` (epoch loop, history, stop flag, snapshots) | Same concept, with a per-epoch callback and background execution | `data/datasets.py` (2D toy sets) becomes an **image dataset loader** (MNIST, then generic) |
| `analysis/failure_detector.py` + `explainer.py` (overfit, underfit, diverge, stall) | Directly useful for the "overfitting / convergence" analysis | `analysis/metrics.py` (2x2 binary confusion matrix) becomes **N-class** |
| `storage/session_store.py`, `replay_store.py` | Basis for run history and comparison (needs caps, see below) | `boundary_computer.py` and the `boundary_viz` page (2D decision boundary) are not applicable; replace with filter / feature-map viz |
| `frontend/styles/theme.py`, `components/loss_curve.py`, `comparison_panel.py`, `training_panel.py`, `architecture_viz.py` | Plotly theme and widgets; restyle for CNN | `progression/level_manager.py` level content and `experiment_configs.py` (they describe MLP/2D challenges): **rewrite for CNN**; the machinery (XP, unlocks, challenge validator, progress store, xp_bar, forge gate) is **kept** |
| `progression/*`, `progress_store.py`, `xp_bar.py`, `challenge_card.py`, `00_forge_gate.py` | **Gamification is kept** (team decision) | Re-theme levels and challenges around CNN concepts (see §2a) |
| `frontend/utils/api_client.py`, `state_manager.py` | Base for the new client | |
| `.devcontainer`, `.gitignore` | Fix, then keep | |

### 2a. Gamification: kept, re-themed for CNN

Levels, XP, unlocks and challenges are not in the objectives and are not graded, but the team wants to keep them as the platform's identity. They count as "quality of the interface" if they stay a **thin layer on top of the real tool**, never a gate that hides graded functionality. Rules:
- **Core features are never locked** in the demo and defense. Add a "free mode / unlock all" switch so the evaluator can reach every page at once.
- Gamification code stays isolated in `progression/` and `frontend/pages/00_forge_gate.py`. The CNN engine does not import from it.
- It is **time-boxed** (Phase 6b, about 2 days) and built after the engine, visualization and experiments work.

Proposed CNN level ladder, reusing the existing validator pattern (strict gate plus partial credit) and the unlock-features mechanism:

| Level | Name (working) | Challenge | Unlocks |
|---|---|---|---|
| 1 | Dense Forge | Dense-only net reaches > 85% val acc on MNIST subset | Conv layers, filter size |
| 2 | Convolution Crucible | 1 conv block beats the dense baseline by ≥ 3 pts | Pooling types, stride and padding |
| 3 | Pooling Trials | Choose and justify max vs avg pool: same accuracy with fewer parameters | Flatten vs GAP, deeper nets |
| 4 | Optimizer Arena | Reach target loss in fewer epochs than the GD baseline (Momentum, RMSprop, Adam) | Optimizer parameters (β, ε) |
| 5 | Overfit Arena | Train/val gap < 5 pts (via architecture or lr and epochs choices) | Run comparison and experiment runner |
| 6 | The Duel | Beat a reference model on accuracy and training time | Replay mode, export |

Existing pieces reused: `level_manager`, `challenge_validator`, `progress_store`, `xp_bar`, `challenge_card`, forge-gate map, insights codex, micro-explainers, and replay (adapted: replay shows filters and feature maps evolving over epochs, not decision boundaries).

---

## 3. Target architecture

```
backend/
  main.py                      FastAPI app (CORS fixed, no traceback leak)
  cnn/                         ← the from-scratch engine (pure NumPy, no framework)
    layers/
      base.py                  Layer ABC: forward, backward, params, grads, output_shape, n_params
      conv2d.py                filters, kernel, stride, padding (im2col/col2im, vectorized)
      pooling.py               MaxPool, MinPool, AvgPool (window, stride; stores argmax/argmin mask)
      flatten.py, gap.py       Flatten, GlobalAveragePooling
      dense.py                 fully connected
      activation.py            ReLU, LeakyReLU, Sigmoid, Tanh (+ Softmax layer)
    init.py                    Xavier/Glorot, He, zeros, (seeded RNG, no global np.random.seed)
    losses.py                  CategoricalCrossEntropy (fused softmax grad = p − y), MSE
    optimizers.py              GradientDescent, Momentum, RMSprop, Adam
    model.py                   Sequential: build(input_shape), shape inference, validate(), summary()
    trainer.py                 mini-batch loop, callbacks, stop flag, timing
    serialization.py           save/load weights (npz)
  data/
    loaders.py                 MNIST idx loader (download once, cache), generic folder/npz loader
    preprocess.py              scale to [0,1], per-channel standardize, one-hot
    splitter.py                train/val/test split (stratified, seeded)
  analysis/                    metrics (N-class), confusion matrix, failure detector, explainer
  inspect/                     filters, feature maps, activation maps, per-layer shapes/params
  jobs/                        background training job manager (thread + progress store)
  routers/                     datasets, models(architecture validate/build), training(jobs), inspect, experiments, predict
  storage/                     runs/experiments (in-memory + JSON/npz persisted to disk)
  tests/                       pytest: gradient checks, shape rules, optimizer maths, API smoke
frontend/
  app.py + pages/
    01_Dataset               load, preview, split, inferred (H, W, C, classes)
    02_Architecture          layer builder, live shape/param table, compatibility errors, diagram
    03_Training              optimizer + hyperparameters, live curves, stop button
    04_Inspection            filters, feature maps, activation maps, intermediate tensors
    05_Evaluation            test metrics, confusion matrix, predict on a new image (upload/draw)
    06_Experiments           run history, multi-run comparison, controlled-experiment helper
  components/                reuse/adapt: loss_curve, comparison_panel, architecture_viz, theme
docs/  report/               report sources, figures exported from experiments
```

**Decisions**
- **Keep FastAPI + Streamlit.** Rewriting the stack would cost a week with no grading benefit. The demo is simpler because the backend already deploys.
- **Training runs as a background job** (thread in the API process, polled by the UI). This is mandatory: the current blocking `/train` cannot report progress or be stopped (see `advancement.md`, issue #4).
- **Performance budget.** Pure NumPy CNN training is slow, so use vectorized **im2col + matmul** for conv, strided views for pooling, float32, and a default MNIST **subset** (e.g. 5–10k train samples) with full-dataset as an option. Target: one epoch of a small CNN in under about 20–30 s on a laptop CPU.
- **Correctness first:** every layer and the full network get a **numerical gradient check** (finite differences). This is the strongest evidence for "mathematical correctness" in the defense.
- **Determinism:** one seeded `np.random.Generator` per run, no global seeding, so experiments change only the intended factor.

---

## 4. Phases and schedule

| # | Dates | Deliverable | Exit criteria |
|---|---|---|---|
| **0** | 16–18 Dec | **Stabilize the base**: repo hygiene, env pinning, devcontainer fix, strip dead gamification, create `tests/` skeleton | Fresh clone runs both services with one command; `__pycache__` untracked |
| **1** | 18–25 Dec | **CNN engine**: Layer base, Conv2D (im2col), Max/Min/Avg pool, Flatten, GAP, Dense, activations, Softmax+CCE, init | Each layer passes a gradient check (rel. error < 1e-5 in float64); shape inference matches a hand-computed table |
| **2** | 25–30 Dec | **Optimizers + trainer**: GD, Momentum, RMSprop, Adam; mini-batch loop; validation each epoch; timing; Sequential `validate()` | Tiny CNN overfits 200 MNIST images to about 100% (sanity); each optimizer reduces loss; unit tests for update rules |
| **3** | 30 Dec–4 Jan | **Data + API**: MNIST loader, generic dataset loader, splits, inferred input shape and classes; routers; background job manager with progress polling and stop | `POST /datasets/load` returns (H, W, C, K); a training job reports live epoch metrics and can be stopped |
| **4** | 4–10 Jan | **UI core**: Dataset, Architecture builder (live shape and parameter table, error messages on mismatch), Training page with live curves | A user builds Conv→Pool→Conv→Pool→Flatten→Dense→Softmax, trains it, and sees curves |
| **5** | 10–15 Jan | **Visualization + evaluation**: filters, feature maps, activation maps, per-layer tensors; confusion matrix; predict-new-image (upload and draw canvas) | All items in the "Visualize…" and "predict" requirements demonstrable |
| **6** | 15–19 Jan | **Experiments**: run registry, comparison table and plots (accuracy, loss, convergence epoch, overfit gap, time); controlled-experiment runner (fix seed and data; vary one factor) | Experiment sets A–D below executed and exported |
| **6b** | 17–20 Jan (parallel with 6) | **Gamification re-theme**: CNN level ladder (§2a), challenge validation against real run metrics, XP, unlocks, "free mode" switch | Levels 1–6 playable end-to-end; free mode exposes everything |
| **7** | 19–22 Jan | **Report, docs, demo**: concise report, README rewrite, commented-code pass, demo script and recorded fallback video; tag release; submit | Submitted on Google Classroom by **22 Jan** |
| — | 22–24 Jan | Buffer, defense rehearsal | Demo rehearsed twice end-to-end |

Phases 1–2 are the critical path: a CNN engine that is wrong or too slow blocks everything. If Phase 2 slips more than 2 days, cut scope as described in section 7.

---

## 5. Requirement → implementation map

| Requirement (objectives §) | Where | Verification |
|---|---|---|
| Load / preprocess / split train, val, test (§3) | `data/loaders.py`, `preprocess.py`, `splitter.py` | unit test on sizes and stratification |
| Generic input dims, #classes from data (§2) | `Sequential.build(input_shape)`, dataset loader returns `(H, W, C, K)` | test with MNIST (28×28×1) and a synthetic 32×32×3, 5-class set |
| Dynamic conv / pool architecture, filters, kernel, stride, padding (§3) | `layers/conv2d.py`, builder UI | grad check across stride/padding combos |
| Activations | `layers/activation.py` | derivative check |
| Max / Min / Avg pooling, window and stride | `layers/pooling.py` | grad check, hand-computed examples |
| Flatten or GAP before FC | `flatten.py`, `gap.py` | grad check |
| N fully connected layers + Softmax output | `dense.py`, `losses.py` | sums-to-1 test; fused softmax-CE gradient equals p − y |
| **Auto dimension-compatibility check** | `Sequential.validate()` returns per-layer error messages; UI shows them live | tests for invalid kernel > input, stride not fitting, Dense after un-flattened tensor |
| Optimizers GD / Momentum / RMSprop / Adam + params | `optimizers.py` | compare against hand-computed 1–2 step updates |
| Hyperparameters (lr, batch, epochs, β's, ε) | training page, schema | schema validation |
| Visualize architecture, filters, feature maps, activations, intermediate computations, tensor dims, params per layer | `inspect/`, page 04, `Sequential.summary()` | manual demo checklist |
| Train / evaluate, learning curves, confusion matrix, predict new image | trainer, page 03 and 05 | N-class confusion matrix test |
| Modify, retrain, compare (accuracy, loss, convergence speed, overfitting, time) | `storage/runs`, page 06 | comparison table columns |
| From-scratch rule | CI-style check: `grep` forbids torch / tensorflow / keras / sklearn / scipy.signal in `backend/cnn` | script in `tests/test_no_frameworks.py` |

---

## 6. Experimental analysis plan (§5, graded)

Fixed for all experiments unless varied: seed, data split, subset size, epochs, batch size, init, base architecture. Repeat each configuration 3 seeds and report mean ± std where time allows.

- **A. Architecture:** depth (1 vs 2 vs 3 conv blocks), filters (8 / 16 / 32), kernel (3 vs 5), Flatten vs GAP.
- **B. Pooling:** Max vs Avg vs Min vs no pooling (accuracy, time, feature-map appearance).
- **C. Optimizers:** GD vs Momentum vs RMSprop vs Adam (convergence speed, final accuracy, stability), with a tuned learning rate for each.
- **D. Hyperparameters:** learning rate (3–4 values), batch size (16 / 64 / 256), epochs (overfitting onset).
- Each experiment gets a one-paragraph hypothesis, result table, curve figure, and a written justification and interpretation, taken from the in-app export.

Report outline (concise): implementation overview and math (conv, pool, softmax-CE, backprop through each layer, optimizer equations), platform walkthrough, experiments A–D, discussion, limitations.

---

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Pure-NumPy conv too slow | im2col + BLAS matmul, float32, subset training, small default nets, optional "fast demo" preset; cap batch × epochs in the API |
| Backprop bugs (conv/pool indices) | gradient checks first, before any UI work; keep layers independent and tested |
| Long training blocks UI | background job + polling; stop flag checked every batch |
| Local env broken (NumPy on Python 3.14 crashes on this machine) | pin Python 3.11/3.12 + NumPy ≥ 2.x wheels; use the devcontainer / venv; document in README |
| Scope too big for 5 weeks (gamification adds work that is not graded) | **Cut order:** (1) draw-canvas predict (keep upload), (2) multi-seed repeats, (3) gamification **polish** (duel, replay, insights; keep the minimal ladder: levels 1–4 + XP), (4) Min-pool UI niceties. Never cut: gradient checks, the four optimizers, the three pools, experiments A–C, and the report. Gamification starts only once Phase 5 exits |
| Memory growth from snapshots/weights | cap snapshots (every N epochs, or only the final weights plus a few checkpoints), store weights as npz on disk, evict old runs |
| MNIST download unavailable at demo | cache idx files in-repo or on disk and ship a small `.npz` subset |

---

## 8. Immediate next steps (this week)

1. Remove tracked `__pycache__`, fix `.gitignore`, pin Python and NumPy versions, fix the devcontainer, commit `objectives.md`.
2. Scaffold `backend/cnn/` with the Layer base class and `tests/`.
3. Implement and gradient-check Dense + Softmax-CE first (simplest path), then Conv2D and pooling.
4. Decide the MNIST subset size. (Gamification decision: **kept**, scheduled as Phase 6b.)
