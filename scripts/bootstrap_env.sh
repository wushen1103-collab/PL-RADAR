#!/usr/bin/env bash
set -euo pipefail

# Create a local virtual environment without recording machine-specific paths.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${PL_RADAR_VENV:-${ROOT}/.venv}"
PYTHON_BIN="${PYTHON:-python3}"

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/python" -m pip install --upgrade pip
"${VENV_DIR}/bin/python" -m pip install -r "${ROOT}/requirements/base.txt"

# Set PL_RADAR_INSTALL_TORCH=1 to install the CUDA-oriented pin file. Users on
# other platforms should install the matching PyTorch build themselves.
if [[ "${PL_RADAR_INSTALL_TORCH:-0}" == "1" ]]; then
  "${VENV_DIR}/bin/python" -m pip install -r "${ROOT}/requirements/torch-cu124.txt"
fi

echo "Environment ready: ${VENV_DIR}"
