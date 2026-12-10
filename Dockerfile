FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirement.txt .
RUN pip install --upgrade pip && \
    if [ -n "${TORCH_INDEX_URL}" ]; then \
        pip install --index-url "${TORCH_INDEX_URL}" torch; \
    fi && \
    pip install -r requirement.txt

COPY . .

EXPOSE 8502 6006

CMD ["python", "app_server.py", "--model", "ppo_layout.zip", "--host", "0.0.0.0", "--port", "8502"]