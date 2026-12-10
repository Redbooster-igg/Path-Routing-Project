# Multi-Car Layout Optimizer (`ppo_layout.zip`)

An interactive web application and PPO training/fine-tuning toolkit for optimizing 2D building layouts to minimize multi-car A* routing cost and tunnel crossings using `ppo_layout.zip` (including locked Priority buildings).

## 0. Quick Setup on a Linux VM (Ubuntu 22.04 / 24.04)

```bash
bash setup_vm.sh
source .venv/bin/activate
```

## 1. Launch the Web Application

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

## 2. Training & Fine-Tuning Commands (`ent_coef = 0.05`)

All commands below assume `.venv` is activated (`source .venv/bin/activate`).

### A. Best Full Curriculum Training (From Scratch -> `ppo_layout.zip`)

`train_best.py` automatically uses all allocated VM CPU cores (`--n-envs 0`) via `SubprocVecEnv`. Stage 1 trains on compact `10–16` grids (`<=4` cars), then Stage 2 fine-tunes on full `14–30` grids (`<=6` cars) with `ent_coef = 0.05`:

```bash
python train_best.py --stage1-steps 131072 --stage2-steps 262144 --steps-per-epoch 4096 --ent-coef 0.05 --eval-episodes 40
```

Quick smoke-test training run:

```bash
python train_best.py --stage1-steps 12288 --stage2-steps 12288 --ent-coef 0.05 --eval-episodes 20
```

### B. Fine-Tune Existing `ppo_layout.zip` Further

Continue training and improving your current `ppo_layout.zip` on the full `LayoutEnv` distribution:

```bash
python train_best.py --finetune --stage2-steps 131072 --steps-per-epoch 4096 --ent-coef 0.05 --eval-episodes 40
```

### C. Direct `rl_layout.py` / `ppo1.py` Training & CLI Evaluation

Train using all CPU cores (`--n-envs 0`) or a specific worker count (e.g. `--n-envs 8`):

```bash
python rl_layout.py --train 131072 --n-envs 0 --device cpu --output ppo_layout.zip
```

Evaluate `ppo_layout.zip` against random valid moves:

```bash
python rl_layout.py --eval --episodes 40 --seed 1
```

Verify environment sanity:

```bash
python rl_layout.py --check
```

## 3. Application Features

- **Curated Presets & Scenario Generator**: Built-in `Crossroads`, `Downtown`, and `6-Car Hub` presets plus custom routable grid generation (`10×10` to `30×30`, `1–6` cars, `0–25%` density).
- **Interactive Board Tools**:
  - **Move**: Click a building and shift it manually to an adjacent empty cell (click or `W`/`A`/`S`/`D`/Arrows).
  - **Paint**: Click or drag to add/remove buildings.
  - **Cars**: Reposition car Start/Goal pins and add or remove cars (`1–6`).
- **Model Playback & Visual Diagnostics**:
  - **Optimize Full Episode** / **Single Model Step** in **Greedy (`argmax`)** or **Stochastic** mode.
  - **Traffic Flow** path animation, **Policy Heatmap** overlay (`ConvPolicy` attention), **Before | After** side-by-side comparison, clickable cost/tunnels chart, and JSON export.

## 4. Project Structure

| File | Purpose |
| --- | --- |
| `app_server.py` | Local HTTP API & `ppo_layout.pt` inference engine |
| `layout_app.html` | Interactive dark-mode Layout Optimizer Studio UI |
| `train_best.py` | 2-stage curriculum training & fine-tuning CLI (`ent_coef=0.05`) |
| `ppo_layout.pt` | Trained `ConvPolicy` + `ConvValue` PPO checkpoint |
| `rl_layout.py` | `LayoutEnv` Gymnasium environment, tunnel-clearance shaping, action masks, CLI |
| `ppo1.py` | Dilated global-context `ConvPolicy` / `ConvValue` networks and PPO trainer |
| `grid.py` | A* pathfinder, road reservation logic, and `TUNNEL_COST = 100` |
| `requirement.txt` | Python dependencies |
