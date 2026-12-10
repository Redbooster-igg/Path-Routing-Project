#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

echo "Creating virtual environment in ${VENV_DIR} using ${PYTHON_BIN}..."
"${PYTHON_BIN}" -m venv "${VENV_DIR}"

"${VENV_DIR}/bin/python" -m pip install --upgrade pip

# Install CPU-only PyTorch first to avoid downloading unused CUDA wheels on CPU VMs.
"${VENV_DIR}/bin/pip" install --index-url https://download.pytorch.org/whl/cpu torch
"${VENV_DIR}/bin/pip" install -r requirement.txt

echo "Verifying environment..."
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}" "${VENV_DIR}/bin/python" rl_layout.py --check

echo ""
echo "VM setup complete. Next steps:"
echo "  source ${VENV_DIR}/bin/activate"
echo "  python train_best.py --stage1-steps 131072 --stage2-steps 262144 --steps-per-epoch 4096 --ent-coef 0.05 --eval-episodes 40"
echo "  python app_server.py --model ppo_layout.zip --host 127.0.0.1 --port 8502"
