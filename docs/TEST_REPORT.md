# LeadWise verification · 20 December 2026

| Check | Observed result |
|---|---|
| Locked project environment, Python 3.13.9 | 16 passed in 6.10 seconds |
| Dependency compatibility | 45 installed packages checked, no conflicts |
| Streamlit AppTest | 8 views exercised |
| SQLite integrity and foreign keys | Passed |
| Original Mac launch and shutdown | Health returned ok at http://127.0.0.1:8501 and managed shutdown cleared the instance record |

XGBoost 3.0.5 was fitted with depths 2 and 4. Depth 2 won within that family and achieved 39.56% top-decile precision and 1.28× lift on the test period. Logistic regression remained the validation winner and achieved 63.23% and 2.05×. The SHAP test verified additivity for every held-out row.

## Locked environment

Each project uses its own uv.lock. Setup checks the local wheel cache first and downloads any missing packages from the [Tsinghua University PyPI mirror](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/) using the hashes in the lock. This choice is local to the project. requirements.lock lists the exact packages installed on Apple Silicon with Python 3.13. Verify the environment with `uv lock --check --offline`, `uv sync --locked --offline --check` and `uv pip check --python .venv/bin/python`. The setup script runs the project tests after preparing the data.

The suite tests fallback ports and ownership checks. Automated navigation cannot establish that every manual interaction or visual detail works on every screen. Use only the stated datasets for comparison.
