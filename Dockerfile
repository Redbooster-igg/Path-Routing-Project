FROM python:3.14-slim

# PyTorch publishes CUDA-enabled Linux wheels. CPU-only wheels can be selected
# at build time with --build-arg TORCH_WHEEL_INDEX=cpu.
ARG PYTORCH_VERSION=2.15.0
ARG TORCH_WHEEL_INDEX=cu130

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Keep dependency installation in its own cached layer.
COPY requirement.txt ./requirement.txt
RUN python -m pip install --upgrade pip && \
    python -m pip install --index-url "https://download.pytorch.org/whl/${TORCH_WHEEL_INDEX}" \
        "torch==${PYTORCH_VERSION}" && \
    python -m pip install -r requirement.txt && \
    python -m pip check

# The server and training services run without root. Named Docker volumes
# mounted over these directories inherit their initial writable permissions.
RUN groupadd --system app && useradd --system --gid app --home-dir /home/app app && \
    mkdir -p /app/checkpoints /app/logs /app/models /home/app /tmp/matplotlib && \
    chown -R app:app /app /home/app /tmp/matplotlib

COPY --chown=app:app . .

USER app

EXPOSE 8502 6006

CMD ["python", "app_server.py", "--model", "ppo_layout.zip", "--host", "0.0.0.0", "--port", "8502"]
