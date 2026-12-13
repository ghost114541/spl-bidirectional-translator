#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n "${VENV:-}" ]]; then
  PY="$VENV/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
  PY="$VIRTUAL_ENV/bin/python"
elif [[ -x .venv/bin/python ]]; then
  PY="$PWD/.venv/bin/python"
else
  PY="$(command -v python3 || true)"
fi
if [[ -z "$PY" || ! -x "$PY" ]]; then
  echo 'Python не найден. Создайте .venv по инструкции readme.txt.' >&2
  exit 2
fi
export KERAS_BACKEND=tensorflow
export PYTHONPATH="$PWD/tools_packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export TF_CPP_MIN_LOG_LEVEL=2
export KERAS_HOME="$PWD/runtime/keras"
export CUDA_CACHE_PATH="$PWD/runtime/cuda_cache"
mkdir -p runtime
# GPU libraries from the selected environment only; CPU needs no CUDA setup.
LIBROOT="$(dirname "$(dirname "$PY")")/lib"
if [[ -d "$LIBROOT" ]]; then
  NVIDIA_LIBS="$(find "$LIBROOT" -path '*/nvidia/*/lib' -type d | paste -sd:)"
  export LD_LIBRARY_PATH="${NVIDIA_LIBS:+$NVIDIA_LIBS:}${LD_LIBRARY_PATH:-}"
fi
exec "$PY" -u "$@"
