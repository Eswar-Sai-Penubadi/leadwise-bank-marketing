# Reading LeadWise

In src/prepare.py, extract reads only the target file through two ZIP layers. validate checks header, count, label, ranges and release digest. prepare persists campaign, scores, evaluation and importance in SQLite and saves the model. Run `.venv/bin/python -m src.prepare --retrain` to intentionally refresh the fit.

In src/scoring.py, features selects job, education, default, housing, loan, previous outcome, previous count and transformed recency. The two recency fields separate a missing date from day zero. Age and marital status stay out of scoring. Duration, final contact count, contact channel, month, weekday and all five economic indicators are excluded because their exact pre-call availability cannot be established.

```python
a, b = periods(len(x))
prob = pipe.predict_proba(x[a:b])[:, 1]
scores = evaluate(y[a:b], prob)
```

train compares the baseline, logistic, forest and boosted candidates. reasons measures score differences after training-reference substitutions. These non-additive changes can involve unrealistic profiles. simulate sorts eligible probabilities in O(n log n), applies capacity and budget and returns None for undefined ratios. app.py caches the saved model by file modification time, so ordinary reruns avoid retraining.

## Data and control flow

A pipeline learns one-hot encoding and numeric scaling from the earliest 24,712 rows. It compares two settings per model against a constant baseline on the next 8,238 rows. The top tenth by score determines the primary selection metric. Average precision and then lower Brier error break model ties. A seeded order breaks tied scores. The final 8,238 rows are held out. The fitted model remains frozen for comparability.



```mermaid
flowchart TD
A[Original CSV] --> B[Validation]
B --> C[Ordered split]
C --> D[Fit and compare]
D --> E[Holdout report]
```


## Interface and tests

app.py selects one view using a sidebar radio. src/ui.py formats Indian currency, renders dataframes and Plotly charts, and protects spreadsheet downloads from formula prefixes. tests/ exercises the calculation layer and Streamlit navigation. scripts/launch.py checks for a free loopback port, records a process identity and opens a healthy server. The setup script installs dependencies before preparation and pytest.

The historical sample comes from one market and contact policy. Training prevalence differs sharply from the test period. Scores are poorly calibrated and there is no causal control group. Five age-17 records remain in history. The prioritisation and budget screens only include adult records. Occupation and education may proxy sensitive characteristics. There is no consent register. This is a historical demonstration only. The logistic SHAP chart explains log-odds. Permutation and single-field replacements provide complementary checks.

## Explaining the selected model

For logistic regression, linear_shap in src/scoring.py calculates exact interventional SHAP contributions on the log-odds scale using the [linear model formula](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html). Multiply each coefficient by the transformed feature value minus its mean over the 24,712 training rows. Sum the one-hot columns belonging to each original field and combine the two recency inputs. Adding the eight contributions to the mean training log-odds reconstructs the selected record’s decision score. The global chart averages absolute contributions over all 8,238 test records. The local chart shows signed contributions. This direct calculation needs no additional SHAP package. It assumes independent interventions and cannot establish causality.

XGBoost 3.0.5 was fitted with depths 2 and 4. Depth 2 won within that family and achieved 39.56% top-decile precision and 1.28× lift on the test period. Logistic regression remained the validation winner and achieved 63.23% and 2.05×. The SHAP test verified additivity for every held-out row.
