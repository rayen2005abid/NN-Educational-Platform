# CNN Forge — a from-scratch CNN platform, played as a game

Interactive educational platform to **design, train and visualize a Convolutional Neural Network implemented
entirely in NumPy** (no PyTorch / TensorFlow / Keras / SciPy: every convolution, pooling layer, gradient and
optimizer is hand-written). Built for the DL course project (submission 22 Jan 2027).

* **Quest mode (game):** 7 realms with stories, restricted toolboxes, server-judged objectives, ⭐ ratings, XP, ranks,
  achievements, discoveries and a leaderboard.
* **Free Lab:** every dataset, block and optimizer unlocked, nothing hidden.
* **Generic:** input height / width / channels and the number of classes are read from the dataset, never hard-coded.

## Quick start

```bash
python -m venv .venv                      # Python 3.11 or 3.12 recommended
.venv\Scripts\activate                    # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

.\scripts\dev.ps1                         # Windows: API :8000 + UI :8501
bash scripts/dev.sh                       # Linux / macOS / Codespaces
```

or by hand, in two terminals:

```bash
cd backend && uvicorn server:app --port 8000      # API   (Swagger: http://localhost:8000/docs)
cd ui      && streamlit run Forge.py              # UI    (http://localhost:8501)
```

MNIST is downloaded once into `backend/data_cache/` (needs internet the first time). The synthetic `shapes`
datasets need nothing. `FORGE_API_URL` points the UI to another backend (default `http://localhost:8000`).

## Tests

```bash
cd backend && python -m pytest -q          # 63 tests: gradient checks, shape rules, optimizers, API, quests, from-scratch guard
cd ui      && python -m pytest tests -q    # UI smoke tests (backend must be running)
```

The backend suite includes **numerical gradient checks** (finite differences, float64) for every layer, for the whole
network and for the fused softmax-cross-entropy shortcut. The same check is available in the UI
(*Free Lab → Verify my backprop*).

## Project requirements → where they live

| Requirement | Implementation |
|---|---|
| Load / preprocess / split train-val-test | `backend/imgdata/datasets.py` (stratified, seeded; MNIST, shapes, shapes RGB, custom `.npz`) |
| Generic input dims & #classes | `Sequential.from_blocks(blocks, input_shape, num_classes)`; output head auto-sized |
| Conv (filters, kernel, stride, padding) | `backend/cnn/layers/conv2d.py` (im2col with slicing, hand-written backward) |
| Max / Min / Avg pooling (window, stride) | `backend/cnn/layers/pooling.py` |
| Flatten, Global Average Pooling | `backend/cnn/layers/flatten.py` |
| Dense + Softmax output | `layers/dense.py`, `layers/activation.py` (Softmax), `losses.py` |
| Activations | ReLU, LeakyReLU, Sigmoid, Tanh (`layers/activation.py`) |
| Loss functions | cross-entropy (fused with softmax), MSE (`cnn/losses.py`) |
| Weight / bias initialisation | He, Xavier, small-normal, zeros (`cnn/init.py`) |
| **Dimension compatibility check** | `analyze_architecture()` — live in the builder, with fix hints |
| GD, Momentum, RMSprop, Adam | `backend/cnn/optimizers.py` (+ optional L2 weight decay) |
| Hyper-parameters | lr, batch, epochs, seed, init, weight decay, optimizer-specific (β, ρ, ε, momentum) |
| Visualize architecture, filters, feature/activation maps, tensor dims, params per layer | builder diagram, *Inspector* page, per-layer table (shapes, params, MACs, receptive field) |
| Train/evaluate, curves, confusion matrix, predict new image | *Results & Predict* page (test set, upload, optional canvas) |
| Modify → retrain → compare (accuracy, loss, convergence, overfitting, time) | *Experiments* page: one factor varied, everything else identical; CSV/Markdown export for the report |

## Architecture

```
backend/                      FastAPI service (python -m uvicorn server:app)
  cnn/                        THE FROM-SCRATCH ENGINE (NumPy only)
    layers/                   conv2d, pooling, flatten/GAP, dense, activations+softmax
    model.py                  block specs → validated Sequential; shape/params/MACs/receptive-field analysis
    losses.py optimizers.py init.py trainer.py gradcheck.py utils.py (im2col / col2im)
  imgdata/                    datasets, splits, MNIST loader
  jobs/                       background training jobs (live progress, stop), run summaries
  game/                       quests, evaluation, XP/ranks/achievements (JSON persistence)
  experiments/                one-factor-at-a-time config transformer
  api/                        HTTP routes (catalog, training, inspection, game, experiments)
  tests/                      pytest suite
ui/                           Streamlit app (Forge.py + pages/), lib/ shared components
scripts/                      dev launchers
```

Training runs in a background thread; the UI polls `/train/{id}` for live curves and can stop it. Quests are judged
server-side from the real metrics of the finished run (the browser cannot fake a score).

### Legacy code

`backend/{core,analysis,progression,routers,storage,models,data,main.py}` and `frontend/` are the previous
"Neural Forge" **MLP** platform (2-D toy data). They are kept untouched for reference and are not used by the CNN
platform; they can be removed once the team agrees.

## Quests

| # | Quest | Teaches | Objective (⭐ tiers) |
|---|---|---|---|
| 1 | The Awakening | flatten, dense, softmax | test accuracy 60 / 72 / 82 % (dense only) |
| 2 | Convolution Crucible | convolution, weight sharing | 70 / 80 / 88 % with ≥ 1 conv |
| 3 | Pooling Trials | max / avg / min pooling, GAP | ≥ 85 % with ≤ 3000 / 1500 / 900 parameters |
| 4 | Optimizer Arena | GD vs Momentum vs RMSprop vs Adam | val loss ≤ 0.9 / 0.5 / 0.3 in 3 epochs (fixed net) |
| 5 | Overfit Arena | overfitting, weight decay | 60 / 70 / 78 % with only 90 images, gap ≤ 18 pts |
| 6 | Realm of Colour | channels, initialisation | 80 / 90 / 95 % on 3-channel images |
| 7 | Digit Citadel (boss) | MNIST, capacity | 88 / 93 / 96 % with ≤ 20 000 parameters, 6 epochs |

Free mode (Forge Gate toggle) unlocks every quest instantly; the Free Lab is always fully open.

## Deployment

* **API → Render** (long-running service; Vercel/serverless cannot run background training): connect the repo, Render reads
  `render.yaml` (build `pip install -r requirements-api.txt`, start `cd backend && uvicorn server:app --workers 1`).
  Keep a single instance: job state is in memory. Player progress is a JSON file and is lost on redeploy on the free tier.
* **UI → Streamlit Community Cloud**: main file `ui/Forge.py`, dependencies `ui/requirements.txt`, and set the secret/env
  `FORGE_API_URL=https://<your-service>.onrender.com`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `FORGE_API_URL` | `http://localhost:8000` | backend URL used by the UI |
| `FORGE_CORS_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | allowed browser origins |
| `FORGE_PROGRESS_FILE` | `backend/storage_data/progress.json` | player progress store |
