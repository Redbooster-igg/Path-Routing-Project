# Docker deployment

## Architecture

The image uses Python 3.12 and the project's existing `app_server.py`, `rl_layout.py`, `ppo1.py`, `grid.py`, and `layout_app.html`. It installs pinned PyTorch 2.14.1 from the official PyTorch wheel index (CUDA 13.0 by default), followed by the dependency versions recorded in `requirement.txt`. The bundled `ppo_layout.zip` and its metadata are included in the image.

The web app remains the default command and binds to `0.0.0.0:8502` in the container. It loads the existing `ppo_layout.zip`. App inference defaults to CPU because each request evaluates a small policy on one layout; pass `--device auto` or `--device cuda` to use GPU inference where available. PPO training and evaluation use their existing `--device auto` behavior, selecting CUDA when available and CPU otherwise. `LayoutEnv`, pathfinding, action masks, and reward logic continue to run as Python environment code on the CPU; GPU access only accelerates PyTorch policy computation and may not speed up end-to-end training.

The image runs as an unprivileged `app` user. Docker named volumes hold training checkpoints, TensorBoard logs, and final models beyond the life of a container. The optional TensorBoard service uses port 6006; it is not needed by the web app.

## Build

Build the default CUDA-enabled PyTorch image. Image construction does not require an NVIDIA GPU:

```bash
docker build -t layout-optimizer .
```

The default build argument is `TORCH_WHEEL_INDEX=cu130`, using the official index `https://download.pytorch.org/whl/cu130` and pinned `torch==2.14.1`. To build a CPU-only PyTorch image instead:

```bash
docker build --build-arg TORCH_WHEEL_INDEX=cpu -t layout-optimizer:cpu .
```

`PYTORCH_VERSION` and `TORCH_WHEEL_INDEX` are Docker build arguments. Change the version only together with an appropriate official PyTorch wheel index.

## CPU application launch

The default command loads the repository's `ppo_layout.zip` and starts the server on container port 8502:

```bash
docker run -d --name layout-optimizer -p 8502:8502 layout-optimizer
```

Open <http://localhost:8502>. The CUDA-enabled image also runs this way without a GPU; PyTorch reports CUDA unavailable and the app uses CPU by default. To use the CPU-only image:

```bash
docker run -d --name layout-optimizer -p 8502:8502 layout-optimizer:cpu
```

Watch application output and startup/model-loading errors with:

```bash
docker logs -f layout-optimizer
```

To use a different model file mounted into the container, keep the actual server arguments and pass `--model` explicitly:

```bash
docker run --rm -p 8502:8502 -v "$PWD/models:/app/models:ro" layout-optimizer \
  python app_server.py --model /app/models/my-model.zip --host 0.0.0.0 --port 8502 --device cpu
```

Inference can be explicitly configured with `--device cpu`, `--device auto`, or `--device cuda`. `auto` uses SB3's automatic device selection; compare response time before using it for this relatively small policy.

## NVIDIA GPU setup and launch

On the host, you need:

- An NVIDIA GPU and a compatible NVIDIA driver.
- Docker Engine.
- NVIDIA Container Toolkit configured for Docker.

Install and configure NVIDIA Container Toolkit on the host using the [NVIDIA Container Toolkit installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Do not install host drivers in the container. Check host access with:

```bash
nvidia-smi
```

The server defaults to CPU inference. To request automatic device selection for inference (which selects CUDA if visible):

```bash
docker run -d --name layout-optimizer-gpu --gpus all -p 8502:8502 layout-optimizer \
  python app_server.py --model ppo_layout.zip --host 0.0.0.0 --port 8502 --device auto
```

The image's default command is still the app server. `docker run ... layout-optimizer python ...` replaces that command with the specified existing CLI. To verify CUDA is visible inside the image:

```bash
docker run --rm --gpus all layout-optimizer python -c 'import torch; print("torch", torch.__version__); print("built CUDA", torch.version.cuda); print("available", torch.cuda.is_available()); print("devices", torch.cuda.device_count()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU fallback")'
```

On a CPU-only host, omit `--gpus all`; CUDA detection should return `False` and PyTorch CPU operations remain available:

```bash
docker run --rm layout-optimizer python -c 'import torch; print("torch", torch.__version__); print("CUDA available:", torch.cuda.is_available()); print("selected device:", "cuda" if torch.cuda.is_available() else "cpu")'
```

## PPO training and persistent output

Create named volumes once. They store model outputs, TensorBoard events, and periodic SB3 checkpoints after the training container exits:

```bash
docker volume create layout-models
docker volume create layout-checkpoints
docker volume create layout-logs
```

Train with CPU:

```bash
docker run --rm --shm-size=2g \
  -v layout-models:/app/models \
  -v layout-checkpoints:/app/checkpoints \
  -v layout-logs:/app/logs \
  layout-optimizer python rl_layout.py --train 131072 --n-envs 1 --device cpu \
  --output /app/models/ppo_layout-trained.zip
```

Train with GPU-enabled PyTorch and automatic device selection:

```bash
docker run --rm --gpus all --shm-size=2g \
  -v layout-models:/app/models \
  -v layout-checkpoints:/app/checkpoints \
  -v layout-logs:/app/logs \
  layout-optimizer python rl_layout.py --train 131072 --n-envs 1 --device auto \
  --output /app/models/ppo_layout-trained.zip
```

The existing `rl_layout.py` flags include `--train TIMESTEPS`, `--resume PATH`, `--output PATH`, `--n-envs N`, `--device auto|cpu|cuda`, and PPO/environment tuning options. To fine-tune the bundled model without replacing it, give the output a different filename:

```bash
docker run --rm --gpus all --shm-size=2g \
  -v layout-models:/app/models \
  -v layout-checkpoints:/app/checkpoints \
  -v layout-logs:/app/logs \
  layout-optimizer python rl_layout.py --train 131072 --resume ppo_layout.zip \
  --output /app/models/ppo_layout-finetuned.zip --n-envs 1 --device auto
```

Training writes checkpoint archives under `/app/checkpoints`, TensorBoard events under `/app/logs`, and the final archive plus metadata at the `--output` path. The commands above do not overwrite the bundled `ppo_layout.zip`. Keep the named volumes; removing a container does not remove them, but deleting a volume does.

Read training stdout directly from the active container (omit `--rm` and assign a `--name` if you want to retrieve it later):

```bash
docker logs -f <training-container>
```

Run TensorBoard against the persistent logs:

```bash
docker run -d --name layout-tensorboard -p 6006:6006 \
  -v layout-logs:/app/logs layout-optimizer \
  tensorboard --logdir /app/logs --host 0.0.0.0 --port 6006
```

Then open <http://localhost:6006>.

## Compose shortcuts

Compose builds the default CUDA-enabled image with the same application command:

```bash
docker compose build app
docker compose up -d app
docker compose logs -f app
```

The existing project CLI is available in the optional profiles:

```bash
docker compose --profile check run --rm check
docker compose --profile train run --rm train
docker compose --profile finetune run --rm finetune
docker compose --profile eval run --rm eval
docker compose --profile monitoring up -d tensorboard
```

These training profiles mount the persistent named volumes `layout_checkpoints`, `layout_logs`, and `layout_models`. Compose training uses automatic device selection and does not request a GPU itself; use the `docker run --gpus all` command above when GPU access is required.

## Troubleshooting

- **`torch.cuda.is_available()` is false:** Confirm `nvidia-smi` works on the host, install/configure NVIDIA Container Toolkit, and launch with `--gpus all`. CUDA-enabled PyTorch can still run on CPU when no GPU is passed through.
- **Driver/runtime incompatibility:** Use a host driver compatible with the CUDA runtime bundled in the selected PyTorch wheel. Changing the Docker CUDA wheel index does not install or update the host driver.
- **No writable checkpoint/log directory:** Run as the image's default `app` user and use Docker-managed named volumes as shown. A host bind mount must be writable by the container UID.
- **Model missing or unreadable:** Check that the path passed to `--model` exists in the container. Startup prints the resolved path; load errors include the model path and selected device.
- **Port already in use:** Change the host side of the mapping, for example `-p 18502:8502` or `-p 16006:6006`.
- **Slow training despite CUDA:** `LayoutEnv` and pathfinding remain CPU-bound Python work. Adjust `--n-envs` for the host and benchmark total training throughput; moving neural network computation to CUDA does not move environment simulation to the GPU.
