# LeadWise · field guide

On macOS, install Python 3.13 and [uv](https://docs.astral.sh/uv/). Open this folder and double-click **setup.command**. The first setup needs internet for missing packages and creates an isolated .venv. Double-click **run.command** to open http://127.0.0.1:8501 or the free port printed by the launcher. Run `./run.command --stop` in the project directory to stop this dashboard.

From this project directory in Terminal, run the following commands.

```bash
./setup.command
./run.command
.venv/bin/python -m pytest -q
```

## Walkthrough

1. **Executive Overview** — Compare cumulative subscriptions with random selection on the test sample.
2. **Customer Analytics** — Filter age and occupation, then compare population size and subscription share by customer characteristics.
3. **Exploratory Data Analysis** — Examine channel, timing and historical campaign segments. Check the quality report.
4. **Model Performance** — Select an estimator to compare precision–recall, calibration and the confusion matrix.
5. **Customer Prioritisation** — Set the adult contact budget and export the ranked CSV with local explanations.
6. **Individual Customer Prediction** — Enter a holdout row number and optionally change a profile to observe score sensitivity.
7. **Campaign Budget Simulator** — Enter capacity, rupee assumptions and a score floor. Inspect expected conversions and ROI.
8. **Explainable AI** — Review the drop in validation average precision after shuffling each feature and compare reach across age groups.

## Imports and exports

Moro, Rita and Cortez (2014), Bank Marketing, UCI, CC BY 4.0. The ordered additional full release spans May 2008 to November 2010 in Portugal. It has 41,188 records, 20 inputs and a yes/no outcome. The raw CSV is preserved. Derived scores, segments and quality tables are local transformations. If unavailable, upload the original ZIP or semicolon CSV on the start screen. The release checksum protects chronology. There are 12 duplicate rows, no blank cells and 4,640 subscriptions. Similar clients can share identical fields, so duplicates remain.

Use the CSV buttons below tables to save the filtered view. Keep personal banking records outside this public-data demo.

## Troubleshooting

- If uv is missing, check the installation link above. Reopen the launcher after installation.
- If startup fails, read .runtime/server.log, run setup.command again and check the printed URL.
- A port conflict triggers a different port. A stale browser tab may point to the old port.
- If an upload fails, follow the example headers, dates and units exactly.
- The project runs on the local computer. Do not expose its port to other machines.

The historical sample comes from one market and contact policy. Training prevalence differs sharply from the test period. Scores are poorly calibrated and there is no causal control group. Five age-17 records remain in history. The prioritisation and budget screens only include adult records. Occupation and education may proxy sensitive characteristics. There is no consent register. This is a historical demonstration only. The logistic SHAP chart explains log-odds. Permutation and single-field replacements provide complementary checks.

## Reproducible installation

Each project uses its own uv.lock. Setup checks the local wheel cache first and downloads any missing packages from the [Tsinghua University PyPI mirror](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/) using the hashes in the lock. This choice is local to the project. requirements.lock lists the exact packages installed on Apple Silicon with Python 3.13. Verify the environment with `uv lock --check --offline`, `uv sync --locked --offline --check` and `uv pip check --python .venv/bin/python`. The setup script runs the project tests after preparing the data.

## Explaining the selected model

For logistic regression, linear_shap in src/scoring.py calculates exact interventional SHAP contributions on the log-odds scale using the [linear model formula](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html). Multiply each coefficient by the transformed feature value minus its mean over the 24,712 training rows. Sum the one-hot columns belonging to each original field and combine the two recency inputs. Adding the eight contributions to the mean training log-odds reconstructs the selected record’s decision score. The global chart averages absolute contributions over all 8,238 test records. The local chart shows signed contributions. This direct calculation needs no additional SHAP package. It assumes independent interventions and cannot establish causality.

XGBoost 3.0.5 was fitted with depths 2 and 4. Depth 2 won within that family and achieved 39.56% top-decile precision and 1.28× lift on the test period. Logistic regression remained the validation winner and achieved 63.23% and 2.05×. The SHAP test verified additivity for every held-out row.
