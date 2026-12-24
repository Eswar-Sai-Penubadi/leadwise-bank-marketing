#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false LOKY_MAX_CPU_COUNT=4
if [ -f /opt/anaconda3/lib/libomp.dylib ]; then
  export DYLD_FALLBACK_LIBRARY_PATH="/opt/anaconda3/lib:/opt/homebrew/opt/libomp/lib:/usr/local/lib:/usr/lib"
fi
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c "import streamlit, pandas, plotly, sklearn, joblib, xgboost" 2>/dev/null; then
  ./setup.command
fi
if [ ! -s database/marketing.sqlite ] || [ ! -s models/leadwise.joblib ]; then
  .venv/bin/python -m src.prepare
fi
exec .venv/bin/python scripts/launch.py "$@"
