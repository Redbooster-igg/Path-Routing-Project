# Multi-Car Layout Optimizer (`ppo_layout.zip`)

An interactive web application and `sb3_contrib.MaskablePPO` training/fine-tuning toolkit for optimizing 2D building layouts to minimize multi-car A* routing cost and tunnel crossings using `ppo_layout.zip` (including locked Priority buildings).

## 0. Quick Start with Docker (Recommended)

Container definitions are provided in `Dockerfile` and `compose.yaml` (using CPU PyTorch on Python 3.12).

Start the web application on **http://127.0.0.1:8502**:

```bash
docker compose up --build app
```

Optional Docker Compose services and profiles:

```bash
# Launch TensorBoard on http://127.0.0.1:6006 (reads ./logs)
docker compose up tensorboard

# Run environment sanity check
docker compose run --rm check

# Train a new model from scratch -> ppo_layout.zip
docker compose run --rm train

# Fine-tune existing ppo_layout.zip (ent_coef=0.05)
docker compose run --rm finetune

# Evaluate ppo_layout.zip vs random valid moves (40 episodes)
docker compose run --rm eval
```

## 1. Local Setup on a Linux VM (Ubuntu 22.04 / 24.04)

```bash
bash setup_vm.sh
source .venv/bin/activate
```

`setup_vm.sh` creates `.venv`, installs CPU-only PyTorch and `requirement.txt`, and verifies the environment via `rl_layout.py --check`.

## 2. Launch the Web Application (Local)

Activate `.venv` and start the Layout Optimizer Studio:

```bash
source .venv/bin/activate
python app_server.py
```

Or run directly in one command:

```bash
.venv/bin/python app_server.py
```

Open **http://127.0.0.1:8502** in your browser (or via SSH port forwarding: `ssh -L 8502:127.0.0.1:8502 -L 6006:127.0.0.1:6006 user@vm`). Optional flags:

```bash
python app_server.py --model ppo_layout.zip --port 8502 --host 127.0.0.1
```

## 3. Training, Fine-Tuning & Evaluation Commands

All commands below assume `.venv` is activated (`source .venv/bin/activate`). Training logs TensorBoard metrics to `./logs`, saves periodic checkpoints to `./checkpoints/`, and writes `<output>.meta.json` alongside the `.zip` archive.

### A. Train From Scratch (`rl_layout.py`)

Use `--n-envs 0` to spawn one `SubprocVecEnv` worker per CPU core (default `LayoutEnv` config: `14–30` grids, `<=6` cars, `6–18%` building density, `10%` locked Priority buildings, `ent_coef = 0.05`):

```bash
python rl_layout.py --train 131072 --n-envs 0 --device cpu --output ppo_layout.zip
```

Optional environment and PPO overrides:
`--min-size`, `--max-size`, `--max-cars`, `--min-density`, `--max-density`, `--steps-per-epoch` (default `8192`), `--minibatch-size` (default `512`), `--train-pi-iters` (default `4`), `--ent-coef` (default `0.05`), `--seed` (default `1`).

### B. Fine-Tune Existing `ppo_layout.zip` Further

Resume training and continue improving your current `ppo_layout.zip`:

```bash
python rl_layout.py --train 131072 --resume ppo_layout.zip --output ppo_layout.zip --n-envs 0 --device cpu --ent-coef 0.05
```

### C. Evaluate, Verify & Monitor

Evaluate `ppo_layout.zip` against random valid moves:

```bash
python rl_layout.py --eval --model ppo_layout.zip --episodes 40 --seed 1
```

Verify environment sanity:

```bash
python rl_layout.py --check
```

Launch TensorBoard locally:

```bash
tensorboard --logdir ./logs --host 127.0.0.1 --port 6006
```

(`ppo1.py` can also be invoked directly for epoch-based training via `--epochs`, `--total-timesteps`, `--resume`, and `--eval`.)

## 4. Application Features

- **Curated Presets & Scenario Generator**: Built-in `Crossroads`, `Downtown`, and `6-Car Hub` presets plus custom routable grid generation (`10×10` to `30×30`, `1–6` cars, `0–25%` building density, `0–50%` locked Priority blocks, configurable seed).
- **Interactive Board Tools**:
  - **Move**: Click a building and shift it manually to an adjacent empty cell (click or `W`/`A`/`S`/`D`/Arrows).
  - **Paint**: Click or drag to add/remove buildings.
  - **Priority**: Click or drag buildings to lock/unlock them as immovable Priority blocks (`Sample Priority %` / `Unlock All`).
  - **Cars**: Reposition car Start/Goal pins and add or remove cars (`1–6`).
  - **Inspect**: Hover cells to inspect cell coordinates, obstacles, and route status.
- **Model Playback & Visual Diagnostics**:
  - **Optimize Full Episode**, **Single Model Step** (`Enter`), **Jump to Best**, and **Play/Pause** (`1x` / `2x` / `5x`).
  - **Neural Network Inspector**: Live Critic Value `V(s)`, `STOP` probability, and top masked policy action candidates.
  - **Traffic Flow** path animation, **Policy Heatmap** overlay (`ConvPolicy` action probabilities), **Current / Initial / Best / Before | After** views, clickable cost/tunnels history, and **Export JSON**.

## 5. Project Structure

| File | Purpose |
| --- | --- |
| `app_server.py` | Local HTTP API & `MaskablePPO` (`ppo_layout.zip`) inference engine |
| `layout_app.html` | Interactive dark-mode Layout Optimizer Studio UI |
| `rl_layout.py` | `LayoutEnv` Gymnasium environment (8-channel observation incl. Priority blocks, tunnel-clearance shaping, action masks) & CLI |
| `ppo1.py` | Dilated global-context `ConvPolicy` / `ConvValue` (`MyPPOPolicy`) networks and `MaskablePPO` trainer/evaluator |
| `grid.py` | A* pathfinder, road reservation logic, and `TUNNEL_COST = 100` |
| `ppo_layout.zip` | Trained `sb3_contrib.MaskablePPO` checkpoint archive |
| `ppo_layout.zip.meta.json` | Saved environment configuration (`env_kwargs`) for `ppo_layout.zip` |
| `Dockerfile` & `compose.yaml` | Containerized `app`, `tensorboard`, `check`, `train`, `finetune`, and `eval` services |
| `setup_vm.sh` | Linux VM `.venv` setup script (CPU PyTorch + `requirement.txt` + `--check`) |
| `requirement.txt` | Python dependencies |
