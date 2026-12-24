#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false LOKY_MAX_CPU_COUNT=4
export UV_HTTP_TIMEOUT=45 UV_HTTP_RETRIES=2 UV_SYSTEM_CERTS=true
mkdir -p .runtime

prepare_project() {
  trap 'echo "Setup stopped. Check .runtime/setup.log and docs/USER_MANUAL.md."; exit 1' ERR
  command -v uv >/dev/null || { echo "Install uv from https://docs.astral.sh/uv/ and try again."; exit 1; }
  if [ -f /opt/anaconda3/lib/libomp.dylib ]; then
    export DYLD_FALLBACK_LIBRARY_PATH="/opt/anaconda3/lib:/opt/homebrew/opt/libomp/lib:/usr/local/lib:/usr/lib"
  fi
  echo "Preparing $(basename "$PWD")"
  # Acquire raw data independently of Python package installation.
  if [ -f src/scoring.py ] && [ ! -s data/raw/bank-additional-full.csv ] && [ ! -s data/raw/uci.zip ]; then
    mkdir -p data/raw
    if curl -fsSL --max-time 65 --retry 1 -o data/raw/uci.part 'https://archive.ics.uci.edu/static/public/222/bank+marketing.zip'; then
      mv data/raw/uci.part data/raw/uci.zip
    else echo "The dashboard also accepts a manual UCI file."; fi
  fi
  export UV_CONCURRENT_DOWNLOADS=3
  # Prefer a previously verified local wheel cache. Keep the pinned graph intact.
  if ! uv sync --locked --offline --no-build; then
    echo "Downloading missing packages from the project’s locked PyPI mirror."
    uv sync --locked --no-build
  fi
  uv pip check --python .venv/bin/python
  .venv/bin/python -m src.prepare
  if [ ! -s models/leadwise.joblib ]; then
    echo "Download the UCI release and place it at data/raw/uci.zip, then rerun ./setup.command."
    exit 1
  fi
  .venv/bin/python -m pytest -q
  echo "Setup tests completed. Double-click run.command to start."
}

prepare_project 2>&1 | tee .runtime/setup.log
