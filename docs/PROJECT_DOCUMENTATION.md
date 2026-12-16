# CNN Forge — Complete Project Documentation

**Project:** Interactive educational platform to design, train and visualize a Convolutional Neural Network implemented
entirely from scratch in NumPy, presented as a quest game.
**Course deliverable:** submission 22 January 2027 · oral defense week of 25 January 2027.
**Repository:** `github.com/rayen2005abid/NN-Educational-Platform` (branch `main`).
**Document date:** 16 December 2026.

This document explains everything that was done: the starting point, the decisions, the mathematics, every module, the
game design, the tests, the bugs found and fixed, deployment, and what remains.

---

## Table of contents

1. [Starting point and goal](#1-starting-point-and-goal)
2. [Review of the existing NN platform](#2-review-of-the-existing-nn-platform)
3. [Decisions](#3-decisions)
4. [System architecture](#4-system-architecture)
5. [The CNN engine (from scratch)](#5-the-cnn-engine-from-scratch)
6. [Data layer](#6-data-layer)
7. [Training service](#7-training-service)
8. [HTTP API](#8-http-api)
9. [Controlled experiments](#9-controlled-experiments)
10. [The game layer](#10-the-game-layer)
11. [The user interface](#11-the-user-interface)
12. [Testing and verification](#12-testing-and-verification)
13. [Problems met and how they were solved](#13-problems-met-and-how-they-were-solved)
14. [Deployment](#14-deployment)
15. [Mapping to the course requirements and grading criteria](#15-mapping-to-the-course-requirements-and-grading-criteria)
16. [Known limitations and honest caveats](#16-known-limitations-and-honest-caveats)
17. [What remains to do](#17-what-remains-to-do)
18. [How to run, test and demo](#18-how-to-run-test-and-demo)
19. [Appendix: file map and history](#19-appendix-file-map-and-history)

---

## 1. Starting point and goal

### 1.1 The assignment (`objectives.md`)
Build an interactive platform that lets a user **design, configure, train and visualize** a CNN **implemented from scratch**:

* Layers: convolution (filters, kernel size, stride, padding), Max/Min/Average pooling (window, stride), Flatten or Global
  Average Pooling, fully connected layers, Softmax output.
* Activations, loss functions, weight/bias initialisation, forward propagation and backpropagation.
* Optimizers: Gradient Descent, Momentum, RMSprop, Adam.
* **Forbidden:** predefined CNN layers, library convolution/pooling, library optimizers or automatic differentiation.
  NumPy is allowed for basic mathematics.
* Generic: MNIST first, but input height/width/channels and the number of classes must never be hard-coded.
* Automatic **dimension-compatibility check** between consecutive layers.
* Visualize architecture, filters, feature maps, activation maps, intermediate computations, tensor dimensions and
  parameters per layer.
* Train and evaluate, learning curves, confusion matrix, predict a new image.
* Modify architecture/optimizer/hyper-parameters, retrain, and compare accuracy, loss, convergence speed, overfitting and
  training time. Experiments must change **one factor at a time** with all other conditions identical.
* Deliverables: working platform, commented source code, concise report, demonstration.

Note: some words in `objectives.md` are missing (for example the lists of pooling types, activations and optimizers, and
"source code must be ___"). The implementation assumes the standard reading (Max/Min/Avg pooling; GD/Momentum/RMSprop/Adam).
This should be double-checked against the original brief.

### 1.2 The additional request
The team asked to keep the **gamification** of the earlier NN platform and "make it very interesting as a game while
keeping the architecture the professor is asking for". The result is a platform with two faces: a **quest mode** (game) and a
**free lab** (everything unlocked, for experiments and the defense).

### 1.3 Environment facts
* Windows 11, 12 logical CPUs. The default Python was 3.14, whose experimental NumPy build crashes on import on this
  machine, so a **Python 3.12 virtual environment** (`.venv`) is used (NumPy 2.2.6).
* Target Python for deployment: 3.11 or 3.12.

---

## 2. Review of the existing NN platform

The repository contained "Neural Forge": a FastAPI backend + Streamlit frontend for a **multilayer perceptron** on 2-D toy
datasets, with a six-level gamified progression. About 6,000 lines of Python and **no tests**. The review was static (the
local NumPy could not be imported at the time); it concluded that the CNN objectives were covered at roughly 0–5 %.

### 2.1 What could be reused
Project layering (routers/core/storage), the idea of a trainer with history, failure-detection concepts, a Plotly dark
theme, the XP/level/unlock concept, API client patterns.

### 2.2 Problems found in the legacy code (all avoided in the new engine)

| Severity | Problem | Location (legacy) |
|---|---|---|
| High | Gradient divided by batch size **twice** (loss returns `grad/n`, backward divides by `n` again), making the effective learning rate shrink with batch size; output derivative cancelled by hand with an `eps` hack | `core/losses.py:15`, `core/neural_net.py:92-101` |
| High | Binary and 2-D only: hard-coded sigmoid output, `input_size=2`, `output_size=1` | `core/neural_net.py:70`, `routers/training.py:57-59` |
| High | `/train` is `async def` but runs blocking CPU work, so `/train/stop` and `/train/status` cannot answer while training: Stop and live progress could not work | `routers/training.py` |
| Medium | Global `np.random.seed` inside model, batcher, dataset generators and splitter (breaks "same conditions" experiments) | several files |
| Medium | Silent per-element gradient clipping inside the optimizer | `core/optimizer.py` |
| Medium | Frontend 60 s timeout with 3 retries would re-launch a whole training run | `frontend/utils/api_client.py` |
| Medium | Unbounded memory: full weights stored as nested Python lists for every epoch | `trainer.py`, `replay_store.py` |
| Medium | Tracebacks returned to clients; CORS `*` with credentials | `main.py` |
| Medium | Dev container never started the backend and installed a non-existent root `requirements.txt` | `.devcontainer` |
| Low | `__pycache__` files committed; sidebar "Replay" link pointing to the Duel page; dead code; no tests | various |

---

## 3. Decisions

| Decision | Reason |
|---|---|
| **Write a new engine** (`backend/cnn/`) instead of patching the MLP code | The MLP engine is binary/2-D and has the double-scaling bug; a CNN needs tensors, shape inference and per-layer backprop |
| **Keep FastAPI + Streamlit** | Already known by the team and deployable; a rewrite would cost days with no grading benefit |
| **Background training jobs** with polling | Required for live curves and a working Stop button |
| **Keep gamification**, but as a thin layer | Team decision; it must never hide graded features, so: Free Lab always fully open, a "free mode" unlocks every quest, and the engine never imports from the game package |
| **Judge quests on the server** | The browser cannot fake a score |
| **Seeded `numpy.random.Generator` everywhere** | Reproducibility and fair one-factor experiments |
| **Float32 for training, float64 for gradient checks** | Speed vs numerical precision for finite differences |
| **MNIST as a class-balanced subset** | A NumPy CNN must train in seconds for an interactive demo |
| **Leave the legacy MLP code untouched** | Deleting it was blocked in-session and not explicitly requested; it is unused and can be removed later |
| **Deploy API on a long-running host (Render), UI on Streamlit Cloud** | Serverless hosts (Vercel) cannot run background training or keep in-memory job state |

---

## 4. System architecture

```
Browser ──► Streamlit UI (ui/)  ──HTTP/JSON──►  FastAPI service (backend/server.py)
                                                   │
        ┌──────────────────────────────────────────┼───────────────────────────────┐
        ▼                       ▼                  ▼                 ▼             ▼
   api/ (routes)          jobs/ (threads)     game/ (quests)   experiments/   imgdata/ (datasets)
        │                       │                  │
        └──────────────► cnn/  (from-scratch NumPy engine) ◄──────────────┘
```

### 4.1 Backend packages

| Package | Role |
|---|---|
| `backend/cnn/` | The engine: layers, model, losses, initialisers, optimizers, trainer, gradient checker, helpers |
| `backend/imgdata/` | Datasets, stratified splits, MNIST download/cache, generated shape datasets, custom `.npz` |
| `backend/jobs/` | `runner.py` (validate, estimate, execute, summarise a run) and `manager.py` (threaded job manager) |
| `backend/game/` | `levels.py` (quests, evaluation, constraints, ranks) and `progress.py` (XP, achievements, discoveries, persistence) |
| `backend/experiments/` | `factors.py`: transform a base config by changing exactly one factor |
| `backend/api/` | FastAPI routers: catalog, training, inspection, game, experiments |
| `backend/server.py` | Application entry (`uvicorn server:app`), CORS, error handler, `/health` |
| `backend/tests/` | pytest suite (63 tests) |
| `ui/` | Streamlit app: `Forge.py`, `pages/`, `lib/`, `tests/` |

### 4.2 Request flow of one training run
1. The UI sends `POST /train/start` with a **run config** (dataset, blocks, optimizer, hyper-parameters, seed, …) and
   optionally a quest id.
2. The server normalises and **validates** the config: epochs ≤ 60, batch 4–512, lr in (0, 5], architecture dimensionally
   valid, ≤ 400 000 parameters, estimated time ≤ 240 s. For quests it also enforces the toolbox and forces the quest's dataset.
3. A `Job` is created and a thread starts. The thread builds the dataset and the `Sequential` model, then calls
   `fit()` with callbacks that update `job.history`, `job.epoch` and the in-epoch batch fraction.
4. The UI polls `GET /train/{id}` every 0.4 s and redraws the HUD and learning curves.
5. When training ends, the runner computes the **summary** (final train/val/test metrics, confusion matrix, per-class
   accuracy, convergence epoch, parameter count, MACs, time, architecture report).
6. A result hook awards **discoveries/achievements** and, for quests, **evaluates the quest** and updates XP, stars and
   unlocks. The UI shows the outcome panel.

---

## 5. The CNN engine (from scratch)

Location: `backend/cnn/`. Pure NumPy. An automated test (`test_from_scratch.py`) fails if any file in `cnn/` imports a
machine-learning/scientific library (torch, tensorflow, keras, jax, sklearn, scipy, cv2, skimage, …) or uses NumPy
shortcuts such as `convolve`, `correlate`, `sliding_window_view`, `as_strided`.

### 5.1 Conventions
* Tensors are **NCHW**: `(batch, channels, height, width)`; flat tensors are `(batch, features)`.
* Layer `input_shape`/`output_shape` exclude the batch axis, e.g. `(1, 28, 28)` or `(128,)`.
* `backward(dout)` receives dLoss/dOutput **already averaged over the batch** and returns dLoss/dInput; parameter gradients
  are stored in the layer (`dW`, `db`). The **loss divides by N exactly once** (this fixes the legacy double-scaling bug).
* Layers have two phases: **shape inference** (`output_shape`, `count_params`, `macs`: pure arithmetic, allocates nothing)
  and **build** (allocates and initialises parameters). Shape inference powers the live dimension checker.

### 5.2 Window extraction: im2col without a library
`cnn/utils.py` implements the sliding window by looping over the (small) kernel offsets and taking **strided slices**:

* `extract_windows(xp, kh, kw, stride, oh, ow)` returns `(N, C, kh, kw, oh, ow)` with
  `out[n,c,i,j,y,x] = xp[n,c, y·s+i, x·s+j]`.
* `scatter_windows(dcols, padded_shape, stride)` is its **exact adjoint** (col2im): each window element adds its gradient back
  to the pixel it was read from. Overlapping windows accumulate, which is precisely the chain rule for a pixel feeding several outputs.
* `conv_output_size(size, kernel, stride, padding)` = `⌊(size + 2p − k)/s⌋ + 1`, with a user-readable error if the window
  is larger than the (padded) input.

### 5.3 Convolution (`layers/conv2d.py`)
Forward (cross-correlation, as in every deep-learning framework), for filter *f*:

```
y[n,f,i,j] = b[f] + Σ_{c,u,v} W[f,c,u,v] · x[n,c, i·s+u−p, j·s+v−p]
H_out = ⌊(H + 2p − k)/s⌋ + 1        params = F·C·k² + F        MACs/sample = F·H_out·W_out·C·k²
```

Implementation: pad → extract windows → reshape to a `(C·k·k, N·H_out·W_out)` matrix → **one matrix product** with the
`(F, C·k·k)` filter matrix → add bias → reshape back.

Backward, with `D` = upstream gradient reshaped to `(F, N·H_out·W_out)`:

```
dW = D · colsᵀ          db = Σ_positions D          dcols = Wᵀ · D   →  col2im → dx (then un-pad)
```

Options: `kernel_size`, `stride`, `padding` (integer, `"valid"` = 0, or `"same"` = (k−1)//2, which keeps the size for stride 1),
`init` (He by default). Works for any number of input channels.

### 5.4 Pooling (`layers/pooling.py`)
Max, Min and Average pooling share one implementation with a window `k` and stride `s` (default stride = window).

| Type | Forward | Backward |
|---|---|---|
| Max | max over the window (argmax stored) | gradient goes **only** to the arg-max pixel |
| Min | min over the window (argmin stored) | gradient goes **only** to the arg-min pixel |
| Average | mean over the window | gradient shared equally, `dout / k²` per pixel |

Overlapping windows (stride < window) are supported; contributions accumulate through `scatter_windows`.

### 5.5 Flatten and Global Average Pooling (`layers/flatten.py`)
* **Flatten:** `(N,C,H,W) → (N, C·H·W)`; backward reshapes the gradient.
* **Global Average Pooling:** `(N,C,H,W) → (N,C)` with `y_c = (1/HW) Σ x_{c,i,j}`; backward spreads `dout/(HW)` over each map.
  Far fewer parameters downstream than Flatten + Dense, and independent of image size.

### 5.6 Fully connected layer (`layers/dense.py`)

```
y = xW + b          dW = xᵀ·δ      db = Σ δ      dx = δ·Wᵀ        params = in·out + out
```
A Dense layer on a non-flat input raises a `ShapeError` that tells the user to insert Flatten or Global Average Pooling.

### 5.7 Activations and Softmax (`layers/activation.py`)
* ReLU: `f(z)=max(0,z)`, `f'=1[z>0]`. LeakyReLU: `f(z)=z` if `z>0` else `αz`. Tanh: `f'=1−tanh²`.
  Sigmoid: evaluated in an **overflow-safe** way (separate branches for `z≥0` and `z<0`), `f'=f(1−f)`.
* **Softmax** (max-shifted for stability): `p_k = e^{z_k − max z} / Σ_j e^{z_j − max z}`. The layer implements the full
  Jacobian-vector product `dz = p ⊙ (dp − Σ_k dp_k p_k)`.
* In the block configuration, an activation is a field of a Conv/Dense block; internally it becomes its own layer.

### 5.8 Losses (`cnn/losses.py`)
* **Categorical cross-entropy:** `L = −(1/N) Σ_n log p[n, y_n]`; `backward` returns `−1/(N·p)` at the true class.
* **Fused softmax + cross-entropy shortcut:** `dL/dz = (p − onehot)/N`. The model uses this when the last layer is Softmax
  and the loss is cross-entropy (numerically stable and faster). A test proves this equals the full path through
  `Softmax.backward`.
* **Mean squared error** against one-hot targets (goes through the Softmax Jacobian), kept so the loss can be an experiment factor.

### 5.9 Initialisation (`cnn/init.py`)
He normal (`N(0, 2/fan_in)`, suits ReLU), Xavier uniform (`±√(6/(fan_in+fan_out))`, suits tanh/sigmoid), small normal
(`N(0, 0.01²)`, naive baseline) and zeros. `fan_in` for a convolution is `C·k²`. All take an explicit `Generator`, so the same
seed gives identical initial weights. Biases start at 0. The auto-added output layer uses Xavier.

### 5.10 Optimizers (`cnn/optimizers.py`)
All update parameters in place from the gradients stored by the layers. Optional **L2 weight decay** adds `wd·w` to the
gradient of weight tensors only (not biases).

```
GD        w ← w − η·g
Momentum  v ← μ·v − η·g ;               w ← w + v
RMSprop   s ← ρ·s + (1−ρ)·g² ;          w ← w − η·g / (√s + ε)
Adam      m ← β₁m + (1−β₁)g ; v ← β₂v + (1−β₂)g² ;  w ← w − η·(m/(1−β₁ᵗ)) / (√(v/(1−β₂ᵗ)) + ε)
```
Default learning rates used as UI starting points: GD 0.1, Momentum 0.05, RMSprop 0.003, Adam 0.003.
There is **no hidden gradient clipping** (the legacy code silently clipped).

### 5.11 The model (`cnn/model.py`)
A user architecture is a list of **blocks** (JSON-friendly dicts):

```
{"type":"conv","filters":8,"kernel_size":3,"stride":1,"padding":"same","activation":"relu"}
{"type":"maxpool"|"minpool"|"avgpool","pool_size":2,"stride":2}
{"type":"flatten"}   {"type":"gap"}   {"type":"dense","units":32,"activation":"relu"}
```
* `expand_blocks` turns blocks into layers and **appends `Dense(num_classes)` + `Softmax`**, so the number of output neurons
  always equals the number of classes in the dataset. Each layer remembers its block index (for the UI).
* `analyze_architecture(blocks, input_shape, num_classes)` is the **dimension compatibility check**. It walks the stack
  without allocating weights and returns, per layer: input/output shape, parameter count, MACs and **receptive field**, plus
  the total parameters/MACs, **warnings** (for example a stride that does not tile the input, leaving pixels ignored) and,
  on the first incompatibility, an explanatory error and the offending block. Typical errors:
  * *Dense after feature maps* → "Insert Flatten or Global Average Pooling first."
  * *Kernel larger than the input* → "Reduce the kernel/pool size, add padding, or remove an earlier pooling layer."
  * *Conv/pool after Flatten* → "Move the convolution before Flatten / Dense layers."
* `Sequential` offers `forward`, `backward`, `loss_and_backward` (with the fused shortcut), `predict(_proba)`,
  `trace` (all intermediate tensors, used by the Inspector), parameter/gradient access, `get_state`/`set_state`, `summary`.
* Receptive field recursion: `r ← r + (k−1)·jump`, `jump ← jump·stride`.

### 5.12 Trainer (`cnn/trainer.py`)
* `fit()` runs mini-batch training with a dedicated shuffling generator (same seed → same batch order), running-average
  training metrics (no extra pass over the data), validation each epoch, per-epoch time, optional callbacks (`on_epoch`,
  `on_batch`), and a **`should_stop` callback checked before every mini-batch**.
* A non-finite loss raises `FloatingPointError("the learning rate is too high for this setup")`.
* `evaluate()` computes loss/accuracy in batches; `confusion_matrix()` is N-class (`cm[i,j]` = true i predicted j).

### 5.13 Numerical gradient checker (`cnn/gradcheck.py`)
Compares analytic gradients with central differences `(L(w+ε) − L(w−ε)) / 2ε` on random entries of every parameter tensor
(float64). It is used by the test suite and exposed in the UI. A subtle point found during development: biases start at 0
and image backgrounds are exactly 0, so many ReLU inputs sit **exactly on the kink** where the derivative is undefined and
finite differences legitimately disagree. The checker therefore sets small random biases first (see §13).

---

## 6. Data layer

Location: `backend/imgdata/datasets.py`. All datasets are `float32` NCHW in [0,1] with integer labels. The platform reads
`input_shape = (C,H,W)` and `num_classes` **from the arrays**.

| Dataset | Shape | Classes | Source |
|---|---|---|---|
| `shapes` | 1×16×16 | 4 (circle, square, triangle, cross) | generated: random position (±`shift` px), size, intensity, Gaussian `noise` |
| `shapes_rgb` | 3×16×16 | 4 | same shapes in random colours: proves multi-channel support |
| `mnist` | 1×28×28 | 10 | downloaded once from public mirrors into `backend/data_cache/`, parsed from IDX files, class-balanced subset |
| custom `.npz` | any | any | arrays `X` (N,H,W[,C]) and `y`; NHWC converted, 0–255 scaled, labels re-mapped |

* **Split:** `stratified_split` keeps class proportions in train/validation/test (default 70/15/15, seeded). MNIST takes
  train and validation from the 60 000 training images and test from the 10 000 test images.
* **Preprocessing:** pixels scaled to [0,1].
* Datasets are memoised (small cache) so repeated analysis calls are fast.

---

## 7. Training service

### 7.1 Run configuration and validation (`jobs/runner.py`)
Fields: `dataset`, `n_train`, `shift`, `noise`, `data_seed`, `blocks`, `optimizer`, `lr`, `weight_decay`,
`optimizer_params`, `epochs`, `batch_size`, `seed`, `init`, `loss`. `normalise()` fills defaults and keeps only the
parameters relevant to the chosen optimizer. `validate()` enforces the limits in §4.2.

**Cost estimate:** `work = 3 · MACs/sample · n_train · epochs` (×3 for forward + backward), time ≈ `work / 2.6·10⁸` (measured
throughput). Runs above 240 s are rejected with a message suggesting fewer epochs, filters or images.

### 7.2 Summary of a finished run (`summarise`)
Final train (≤ 1000 samples, honest evaluation after training), validation and test loss/accuracy; **gap** = train − validation
accuracy; best validation accuracy; **convergence epoch** = first epoch reaching ≥ 95 % of the best validation accuracy;
`n_params`; `macs`; training time; confusion matrix; per-class accuracy; the architecture report; which block families
were used (conv / pooling / GAP).

### 7.3 Job manager (`jobs/manager.py`)
* One thread per job, a semaphore allows **2 concurrent jobs**; at most 60 jobs are kept (finished ones are evicted first).
* States: `queued → running → done | stopped | failed`. The snapshot exposes epoch, batch fraction, history, elapsed time.
* Stop sets an event that the training loop checks per mini-batch. Failures return the error text to the UI.
* A result hook runs when a job ends (game awards).

### 7.4 Measured performance (this machine)
* 16×16 gray shapes, 2-conv CNN, 800 images: about 0.4 s/epoch.
* RGB shapes: about 0.7 s/epoch.
* MNIST subset (3 000 images), 2-conv CNN with 9 098 parameters: about 3.3 s/epoch; 96 % validation accuracy after 3 epochs.
* Hosted free tiers will be slower.

---

## 8. HTTP API

Base path `/api/v1`; interactive docs at `/docs`; health check at `/health`.

| Group | Endpoint | Purpose |
|---|---|---|
| Catalog | `GET /catalog` | blocks (with parameter ranges), optimizers (defaults), initialisers, losses, datasets: the UI hard-codes nothing |
| | `GET /datasets/{name}` · `GET /datasets/{name}/samples` | dataset info (inferred dimensions) and sample images |
| Training | `POST /architecture/analyze` | live dimension check + parameters/MACs/receptive field + time estimate |
| | `POST /train/start` | start a job (optionally with `level_id` for a quest) |
| | `GET /train/{id}` · `POST /train/{id}/stop` | poll progress / results · stop |
| | `GET /runs?player=` · `POST /runs/compare` | list finished runs · side-by-side metrics and curves |
| | `POST /diagnostics/gradcheck` | numerical vs analytic gradients for the user's architecture |
| Inspection | `GET /inspect/{id}/filters` | learned kernels of every conv layer |
| | `POST /inspect/{id}/activations` | all intermediate tensors for a dataset image or an uploaded image |
| | `GET /inspect/{id}/errors` | misclassified test images |
| | `POST /demo/convolve` · `POST /demo/pool` | Codex playground, running the engine's own layers, with the arithmetic of one output cell |
| Game | `GET /game/quests` · `GET /game/quests/{id}` | quest definitions |
| | `GET /game/player` · `POST /game/free-mode` · `GET /game/leaderboard` | profile, free mode, ranking |
| Experiments | `GET /experiments/factors` · `POST /experiments/start` · `GET /experiments/{id}` · `POST /experiments/{id}/stop` | controlled experiments |

Security/robustness: errors return short messages (no stack traces; details stay in the server log); CORS is limited to
configured origins without credentials; all numbers are sanitised (NaN/inf → null) before JSON encoding.

---

## 9. Controlled experiments

`experiments/factors.py` exposes `apply_factor(base_config, factor, value)`, which **copies the base config and changes
exactly one thing**. Seed, data split, number of epochs, batch order and initial weights are inherited, so differences in
the result are attributable to the factor.

Factors: `optimizer` (each optimizer uses its recommended learning rate unless "same lr" is ticked), `lr`, `batch_size`,
`epochs`, `weight_decay`, `init`, `pooling` (max/avg/min/none), `kernel_size`, `filters`, `depth` (number of conv+pool blocks,
filters doubling), `head` (Flatten vs GAP), `activation`.

The experiment worker runs the configurations **sequentially** (not in parallel) so that measured training times are
comparable. The UI shows live curves, a comparison table (test/val accuracy, gap, validation loss, convergence epoch, time,
parameters), bar charts, an **auto-written summary** (best accuracy, fastest convergence, largest overfitting gap) and
**CSV / Markdown downloads** to paste into the report.

---

## 10. The game layer

### 10.1 Design principles
* A quest is a **real machine-learning task** with a story, a restricted toolbox and measurable objectives.
* **The server is the referee**: the quest dataset is forced, the toolbox (blocks, optimizers, epochs, weight decay, fixed
  architecture) is enforced at `POST /train/start`, and the objectives are evaluated on the real test metrics.
* Quests unlock sequentially; unlocking also grants tools. **Free mode** and the **Free Lab** keep everything accessible.

### 10.2 The seven quests
Thresholds were **calibrated by running reference solutions** (they are not guesses).

| # | Quest | Dataset | Toolbox | Objective (★ / ★★ / ★★★) | Reference results observed |
|---|---|---|---|---|---|
| 1 | The Awakening 👁️ | shapes, 800 imgs | flatten, dense; GD/Momentum; ≤ 10 epochs | test acc ≥ 60 / 72 / 82 % | Dense-32: GD lr 0.1 → 73.7 %; Momentum 0.05 → 85.3 % |
| 2 | Convolution Crucible 🔥 | shapes, shift 4, noise 0.2 | + conv, maxpool; GD/Momentum/Adam; ≤ 8 | ≥ 70 / 80 / 88 %, must use a conv | 2-block CNN, Adam: 85.3 %; Dense-32: 58.7 % |
| 3 | Pooling Trials 🌊 | shapes, noise 0.2 | all blocks; all optimizers; ≤ 8 | parameters ≤ 3000 / 1500 / 900, with test acc ≥ 85 % and a pooling layer | 852 params (conv4-pool-conv8-pool-flatten) → 92.0 %; 1 316 params with GAP → 92.0 % |
| 4 | Optimizer Arena ⚡ | shapes, **fixed architecture**, ≤ 3 epochs | all optimizers | validation loss ≤ 0.9 / 0.5 / 0.3 | GD 0.1: 0.92; Momentum 0.05: 0.275; Adam 0.01: 0.426; RMSprop 0.003: 0.80; Adam 0.003: 0.83 |
| 5 | Overfit Arena 🪞 | shapes, **90 train images**, noise 0.25, ≤ 30 epochs | all + weight decay | test acc ≥ 60 / 70 / 78 %, gap ≤ 18 pts | GAP net, Adam 0.01: 72.3 % (gap +11.6); big dense net: gap +57 → fails the gate |
| 6 | Realm of Colour 🌈 | shapes_rgb (3 channels) | all + weight decay + init choice | ≥ 80 / 90 / 95 %, must use a conv | 2-block CNN with 16 filters: 93.3 % |
| 7 | Digit Citadel (boss) 🏰 | MNIST, 2 000 imgs, ≤ 6 epochs | everything | ≥ 88 / 93 / 96 %, ≤ 20 000 params | 2-block CNN (9 098 params), Adam 0.003: 94.5 %; with GAP only 73.4 % |

Each quest also carries a Codex reference list and a hint. Stars are counted as **consecutive tiers**, and only if all
gates pass.

### 10.3 Progression
* **XP:** first clear of a quest gives its XP (100–400); each additional star gives +25; each newly **discovered tool** gives
  +10 (14 discoverable: 7 block types, 4 optimizers, 3 datasets), which rewards exploring everything the course requires.
* **Ranks:** Apprentice Smith (0) · Forge Journeyman (150) · Vision Engineer (400) · Network Architect (800) · Grandmaster of the Forge (1300).
* **Achievements (10):** First Spark, Tiny but Mighty (≥ 85 % with < 1 500 parameters), Pool Master (tried Max, Min, Avg),
  Optimizer Whisperer (tried all 4), Gradient Guardian (passed a gradient check on own network), Spectrum Walker (trained on
  3 channels), Perfectionist (3 stars), Overfit Slayer (cleared quest 5 with gap < 5 pts), Cartographer (all discoveries),
  Grandmaster (all quests cleared).
* **Persistence:** progress is stored per pilot name in a JSON file (atomic write); no password. A **leaderboard** ranks pilots by XP.

---

## 11. The user interface

Streamlit app in `ui/` (entry `Forge.py`, pages in `pages/`, shared code in `lib/`). Dark "forge" theme with neon accents,
animated XP bar, star ratings, quest cards, achievement tiles, toast notifications and balloons on a 3-star clear.

| Page | Content |
|---|---|
| **Forge Gate** (`Forge.py`) | pilot login; rank and XP bar; 7-quest map (locks, stars, best score); achievements; discoveries; leaderboard; free-mode toggle |
| **Quests** | story, objectives, toolbox pills, Codex excerpts, hint; block builder (or fixed architecture); training form; launch; live battle HUD; outcome panel (stars, XP, unlocks, requirements, achievements) |
| **Free Lab** | dataset chooser with options and sample preview showing inferred dimensions; templates (Dense baseline, Tiny CNN, LeNet-style, Deep + GAP); full builder; training form; **gradient-check button**; run label; launch |
| **Results & Predict** | metrics; learning curves; confusion matrix; accuracy per class; over/underfitting hints; **predict** from the test set, an uploaded image (resized/converted to the network input) or an optional drawing canvas; misclassified gallery |
| **Inspector** | learned filters per conv layer; feature/activation maps for every layer with statistics (including the share of zeros after ReLU); the full tensor-flow table (shapes, parameters, MACs, receptive field) and the architecture diagram |
| **Experiments** | choose base config and a factor, run, live comparison, table, charts, auto-summary, CSV/Markdown export |
| **Codex** | 20 lessons with LaTeX formulas; interactive convolution lab (preset or custom kernel, stride, padding, the exact arithmetic of a chosen output pixel) and pooling comparison |

### 11.1 Architecture builder
Add, edit, reorder (↑/↓) and delete blocks; each row shows its resulting output shape; the dimension checker displays
✓/✗, the first incompatibility with an explanation, warnings, parameter count, MACs, estimated training time, a **volume
diagram** (height ∝ spatial size, thickness ∝ channels) and the per-layer table. Quests restrict the available block types or
fix the architecture.

### 11.2 Live training view
A battle-style HUD (epoch, train/val accuracy, validation loss, an "error dragon" health bar that shrinks as validation
accuracy rises), a progress bar interpolated by batch, live learning curves, a training log and a **Stop** button.

---

## 12. Testing and verification

### 12.1 Backend: 63 tests (`cd backend && python -m pytest -q`)
* **Gradient checks (29)**: conv across 7 stride/padding combinations and non-square inputs, Max/Min/Avg pooling across
  4 window/stride combinations (including overlapping), Flatten, GAP, Dense, all activations, Softmax, the **full CNN** with
  cross-entropy and MSE, and equality of the fused softmax-CE path with the full Jacobian path. Relative error < 1e-5.
* **Engine tests**: output size formula and parameter counts; error messages for Dense without Flatten, oversized kernel,
  pooling after Flatten, too many pools; receptive-field growth; **generality** over four (shape, classes) combinations;
  stratified split; same seed → same weights; the hand-computed update rules of GD, Momentum, RMSprop and Adam; Adam's
  first step ≈ lr·sign(g); weight decay applies to weights only; every optimizer reduces the loss; a CNN overfits 64 images
  to > 95 %; the stop flag works.
* **API tests**: catalog; analyze success/error; a complete sandbox training job with inspection endpoints; rejection of invalid
  and too-expensive runs; the **quest flow** (locked quest → 403, illegal block → 400, epoch limit → 400, dataset overridden by
  the server, XP and unlocks granted); gradient-check endpoint and its achievement; a controlled experiment (parameter counts
  equal when only the pooling type changes); no traceback leakage.
* **From-scratch guard (2)**: no forbidden imports, no NumPy convolution shortcuts.

### 12.2 UI: 10 smoke tests (`cd ui && python -m pytest tests -q`, backend running)
Every page renders without exception using Streamlit's `AppTest`; a full **Lab training flow** (click Train, then open Results
and Inspector on the finished run) and a **Quest flow** (launch, outcome panel appears) are executed.

### 12.3 What was *not* verified
The UI has not been reviewed visually in a real browser by the developer, and the live-training view has not been exercised
under high latency apart from the fix described in §13.5.

---

## 13. Problems met and how they were solved

1. **NumPy crash on Python 3.14.** The default interpreter's experimental NumPy build segfaults on import. Solution: a
   Python 3.12 virtual environment; requirements pinned to `numpy>=1.26,<2.3`.
2. **Gradient-check tolerance.** The first conv test failed at 3.6e-6 because the metric divided by tiny gradient entries.
   The metric now divides by the largest gradient magnitude of the tensor.
3. **ReLU kink in the UI gradient check.** The "Verify my backprop" feature reported a mismatch on the conv bias (1.6 % error)
   even though backprop was correct: with zero biases and zero image background, pre-activations were exactly 0, where
   ReLU is not differentiable. Solution: set small random biases before checking.
4. **Quest calibration.** First thresholds were unachievable (level 3 with noise 0.3, level 5 with tiny GAP nets under-fitting)
   or too easy (level 1). Reference solutions were trained and thresholds, noise and image counts were adjusted; the final
   values are in §10.2.
5. **Duplicate Plotly key on the hosted UI** (`StreamlitDuplicateElementKey`). The live chart's key used job id, epoch count and
   state; on a slower host several polls in the same epoch produced the same key. Fixed with a per-redraw counter in the
   training view and in the experiments view (commit `6a4672b6`).
6. **Vercel deployment failure** (`PYTHON_ENTRYPOINT_NOT_FOUND`). Vercel found the legacy `frontend/app.py` (no `app` variable)
   and, more fundamentally, serverless hosting cannot run background training, in-memory jobs, a writable disk or
   multi-minute requests. Decision: API on Render, UI on Streamlit Cloud (§14).
7. **Shell artefacts.** A mistaken heredoc left a system Python 3.14 process spinning, and a test server can keep
   port 8000; both are environment issues, not project defects.

---

## 14. Deployment

| Component | Host | Configuration |
|---|---|---|
| API | **Render** (web service) | `render.yaml`: build `pip install -r requirements-api.txt`; start `cd backend && uvicorn server:app --host 0.0.0.0 --port $PORT --workers 1`; health check `/health`; `PYTHON_VERSION=3.12.3` |
| UI | **Streamlit Community Cloud** | main file `ui/Forge.py`, dependencies `ui/requirements.txt`, secret `FORGE_API_URL="https://<service>.onrender.com"` |
| Local | `run.cmd` (Windows) / `scripts/dev.sh` | creates `.venv`, installs requirements, starts API :8000 and UI :8501 |

Constraints: keep **one worker/instance** (job state is in memory); free tiers sleep when idle (first request can take about
a minute) and Render's free disk is ephemeral (player progress resets on redeploy). **Vercel is not suitable** for this
backend. Environment variables: `FORGE_API_URL` (UI → API), `FORGE_CORS_ORIGINS`, `FORGE_PROGRESS_FILE`.

---

## 15. Mapping to the course requirements and grading criteria

### 15.1 Requirements

| Requirement | Where | Evidence |
|---|---|---|
| Load, preprocess, split train/val/test | `imgdata/datasets.py` | stratified-split test |
| Generic dimensions and classes | `Sequential.from_blocks`, output head auto-sized | `test_nothing_is_hard_coded` (4 combinations) |
| Conv with filters/kernel/stride/padding | `layers/conv2d.py` | gradient checks |
| Max/Min/Avg pooling with window/stride | `layers/pooling.py` | gradient checks |
| Flatten / GAP | `layers/flatten.py` | gradient checks |
| FC layers + Softmax | `layers/dense.py`, `activation.py` | gradient checks, full CNN |
| Activations, losses, initialisation | `activation.py`, `losses.py`, `init.py` | tests |
| Forward and backprop | all layers | numerical gradient check on every layer and the whole CNN |
| GD / Momentum / RMSprop / Adam | `optimizers.py` | hand-computed update tests |
| Dimension compatibility check | `analyze_architecture` | tests + live UI |
| Hyper-parameters | training form | schema validation tests |
| Visualization (architecture, filters, feature/activation maps, intermediate tensors, shapes, params/layer) | builder, Inspector | render tests |
| Train/evaluate, curves, confusion matrix, predict new image | Results & Predict | API + UI tests |
| Modify, retrain, compare | Experiments | API test; **experiments themselves still to be executed** |
| From scratch | `cnn/` | `test_from_scratch.py` |

### 15.2 Evaluation criteria (§7 of the brief)

| Criterion | How the project addresses it |
|---|---|
| Compliance with the from-scratch requirement | automated import/shortcut guard; hand-written adjoint pairs (im2col/col2im) |
| Mathematical correctness and understanding | numerical gradient checks (tests + in-app), equations in code docstrings and in the Codex |
| Flexibility and generality | block-based architecture, any (C,H,W) and class count, custom `.npz`, 4 optimizers, 3 poolings, 4 activations, 4 initialisers, 2 losses |
| Quality of the interface and educational visualizations | builder with live shapes and diagram, Inspector, Codex lab, live training HUD |
| Justification of choices | quest calibration data, Codex lessons, auto-summary of experiments (the written justification belongs in the report) |
| Relevance of experiments and interpretation | controlled-experiment runner with 12 factors and exports (execution and analysis pending) |
| Code quality, modularity, documentation | separated packages, 63 + 10 tests, docstrings, README, this document |

---

## 16. Known limitations and honest caveats

* Jobs, runs and experiments are **in memory**; they are lost when the API restarts (game progress is persisted).
* Pilot identity is a **name without a password**; anyone can open another pilot's profile by typing the name.
* MNIST is a **balanced subset** (1 500–3 000 training images by default), not the full 60 000.
* At most **2 concurrent jobs**; simultaneous runs make timing measurements noisy (experiments run sequentially for this reason).
* The optional **drawing canvas** needs `streamlit-drawable-canvas`; upload and test-set prediction work without it.
* The UI has **not been inspected visually in a browser** by the developer; layout/colour issues may exist.
* The Quest UI test accepts either outcome (cleared or not), since the default starter may or may not meet the first tier.
* The **legacy MLP code** (`backend/{core,analysis,progression,routers,storage,models,data}`, `backend/main.py`, `frontend/`) and tracked
  `__pycache__` files are **still in the repository**; they are unused.
* Free hosting tiers are slower than a laptop; the final demo should rely on a local run (`run.cmd`) with the hosted version as backup.
* `objectives.md` has missing words; assumptions are stated in §1.1.

---

## 17. What remains to do

1. **Execute the graded experiments** (architecture depth/filters/kernel/head; pooling types; four optimizers; learning rate,
   batch size, epochs/overfitting) with several seeds, and export the tables from the Experiments page.
2. **Write the concise report**: implementation (the mathematics of §5), platform walkthrough, experiments, analysis and justification, limitations.
3. **Prepare and rehearse the demo** (suggested script: Forge Gate → Quest 2 build + dimension error demonstration → train → Inspector →
   gradient check → controlled experiment → Results/predict an uploaded digit).
4. **Review the UI in a browser** and polish layout and wording.
5. **Repository cleanup** after team agreement: remove the legacy MLP code, the tracked `__pycache__` files, and the unused old `requirements`.
6. Optional: deterministic quest-clear UI test, drawing canvas, a rival "duel" in the boss quest, persistent storage for hosted progress.

---

## 18. How to run, test and demo

```bash
# one click on Windows
run.cmd

# manual
python -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt
cd backend && uvicorn server:app --port 8000        # API + docs at /docs
cd ui && streamlit run Forge.py                      # UI at :8501

# tests
cd backend && python -m pytest -q                    # 63 tests
cd ui && python -m pytest tests -q                   # 10 UI smoke tests (backend running)
```

**Demo checklist:** (1) show the live dimension error by putting Dense directly after Conv, then fix it with Flatten;
(2) train a CNN and watch the live curves; (3) open the Inspector for filters and feature maps; (4) run the gradient check
and explain the finite-difference comparison; (5) run one controlled experiment (for example Max vs Avg vs Min pooling) and show
the exported table; (6) predict an uploaded image; (7) briefly show a quest with stars and XP.

---

## 19. Appendix: file map and history

### 19.1 File map

```
backend/
  server.py                      FastAPI application
  pytest.ini
  cnn/    errors.py utils.py init.py losses.py optimizers.py model.py trainer.py gradcheck.py
          layers/ base.py conv2d.py pooling.py flatten.py dense.py activation.py
  imgdata/datasets.py
  jobs/   runner.py manager.py
  game/   levels.py progress.py
  experiments/factors.py
  api/    util.py catalog.py training.py inspection.py game_routes.py experiments_routes.py
  tests/  conftest.py test_gradients.py test_engine.py test_api.py test_from_scratch.py
ui/
  Forge.py
  pages/  1_Quests.py 2_Lab.py 3_Results.py 4_Inspector.py 5_Experiments.py 6_Codex.py
  lib/    api.py theme.py charts.py state.py builder.py battle.py configform.py runpick.py content.py
  tests/test_pages_smoke.py
scripts/dev.ps1 dev.sh   run.cmd   requirements.txt   requirements-api.txt   render.yaml
docs/PROJECT_DOCUMENTATION.md    plan.md   advancement.md   README.md   objectives.md
(legacy, unused) backend/{core,analysis,progression,routers,storage,models,data}  backend/main.py  frontend/
```

### 19.2 History

| Date (2026) | Commit | Change |
|---|---|---|
| 16 Dec | `b7854190` | CNN Forge: engine, data, jobs, API, game, UI, tests, docs, launchers |
| 16 Dec | `4257a3ad` | Render blueprint, API/UI requirements, deployment section |
| 16 Dec | `6a4672b6` | Fix duplicate Plotly key during live training |

Companion documents: `plan.md` (implementation plan and schedule), `advancement.md` (status and issue tracker), `README.md` (quick start).
