# Term deposit propensity and campaign planning

## Abstract

A relationship manager has fewer call slots than eligible leads. LeadWise evaluates how well a ranking can concentrate historical subscriptions and allows a manager to explore assumptions about call cost and value. Logistic regression with C = 2 ranked first on validation. On the chronological test slice, the top 824 rows contained 521 subscriptions (63.23%) against 30.83% overall, or 2.05× lift. ROC-AUC was 0.580, average precision 0.431 and Brier error 0.262. At 0.50 the model correctly flagged 182 of 2,540 subscribers, so recall was only 7.17%. See the [model comparison](../examples/evaluation.csv).

## Introduction and business problem

The score concentrates responses in a small segment, but misses many subscribers at a fixed threshold. A manager should assess the ranking at actual capacity and separately validate monetary estimates.

## Objectives

- Filter age and occupation, then compare population size and subscription share by customer characteristics.
- Examine channel, timing and historical campaign segments. Check the quality report.
- Select an estimator to compare precision–recall, calibration and the confusion matrix.
- Set the adult contact budget and export the ranked CSV with local explanations.
- Enter a holdout row number and optionally change a profile to observe score sensitivity.
- Enter capacity, rupee assumptions and a score floor. Inspect expected conversions and ROI.
- Review the drop in validation average precision after shuffling each feature and compare reach across age groups.

## Dataset

Moro, Rita and Cortez (2014), Bank Marketing, UCI, CC BY 4.0. The ordered additional full release spans May 2008 to November 2010 in Portugal. It has 41,188 records, 20 inputs and a yes/no outcome. The raw CSV is preserved. Derived scores, segments and quality tables are local transformations. If unavailable, upload the original ZIP or semicolon CSV on the start screen. The release checksum protects chronology. There are 12 duplicate rows, no blank cells and 4,640 subscriptions. Similar clients can share identical fields, so duplicates remain.

## Technology stack

Python 3.13, pandas, NumPy, scikit-learn, Joblib, SQLite, Plotly, Streamlit and pytest. XGBoost 3.0.5 was evaluated at two depths.

## System architecture

```mermaid
flowchart TD
A[UCI release] --> B[Preparation]
B --> C[SQLite]
B --> D[Joblib pipeline]
C --> E[Streamlit]
D --> E
```


[Additional diagrams](ARCHITECTURE.md)

## Methodology and algorithms

A pipeline learns one-hot encoding and numeric scaling from the earliest 24,712 rows. It compares two settings per model against a constant baseline on the next 8,238 rows. The top tenth by score determines the primary selection metric. Average precision and then lower Brier error break model ties. A seeded order breaks tied scores. The final 8,238 rows are held out. The fitted model remains frozen for comparability.

## Implementation

In src/prepare.py, extract reads only the target file through two ZIP layers. validate checks header, count, label, ranges and release digest. prepare persists campaign, scores, evaluation and importance in SQLite and saves the model. Run `.venv/bin/python -m src.prepare --retrain` to intentionally refresh the fit.

In src/scoring.py, features selects job, education, default, housing, loan, previous outcome, previous count and transformed recency. The two recency fields separate a missing date from day zero. Age and marital status stay out of scoring. Duration, final contact count, contact channel, month, weekday and all five economic indicators are excluded because their exact pre-call availability cannot be established.

```python
a, b = periods(len(x))
prob = pipe.predict_proba(x[a:b])[:, 1]
scores = evaluate(y[a:b], prob)
```

train compares the baseline, logistic, forest and boosted candidates. reasons measures score differences after training-reference substitutions. These non-additive changes can involve unrealistic profiles. simulate sorts eligible probabilities in O(n log n), applies capacity and budget and returns None for undefined ratios. app.py caches the saved model by file modification time, so ordinary reruns avoid retraining.

## Mathematical concepts

### Response rate

Subscribers divided by records. The entire sample has 4,640 subscriptions in 41,188 observations, about 11.27%.

### Precision at capacity

Subscribers among the first k ranked rows divided by k. With 824 slots and 521 subscribers, precision is 63.23%.

### Lift

Selected response divided by the same population’s response. The observed top tenth yielded 2.05 times the holdout average.

### Cost per acquisition

Spend divided by expected conversions. Spending ₹1,000 to get 10 conversions implies ₹100 each. It is undefined at zero conversions.

### Term deposit

The customer supplies funds for a term at agreed conditions. Principal must eventually be repaid. A manager should use contribution after costs in the budget.

### Relationship manager

A banker responsible for customer needs and long-term relationships. Permission to contact and product suitability come before ranking.

### Campaign

A group of planned contacts around an offer. A recorded response could have happened without the contact.

### Credit, housing and personal loans

Credit is borrowed money. Housing loans usually finance property and a personal loan may fund many uses. A default is failure to meet agreed obligations. The file contains indicators, not balances.

### Forecast value and ROI

Sum the selected probabilities for expected conversions. Multiply by assumed net contribution per conversion. ROI equals (value − spend) / spend. This leaves out fixed costs and causal uncertainty.

### Probability and odds

For probability p, odds are p / (1 − p). The logistic model learns a linear function of features for log odds. A score of 0.2 corresponds to 1 to 4 odds.

### Precision, recall and F1

Precision = TP / (TP + FP), recall = TP / (TP + FN) and F1 is their harmonic mean. A false positive uses capacity and a false negative misses a labelled responder.

### Calibration and drift

A well-calibrated score of 20% means about 20 successes per 100 comparable cases. Drift is a change over time in the input or outcome pattern. A low training base rate can cause underprediction.

## Results

Logistic regression with C = 2 ranked first on validation. On the chronological test slice, the top 824 rows contained 521 subscriptions (63.23%) against 30.83% overall, or 2.05× lift. ROC-AUC was 0.580, average precision 0.431 and Brier error 0.262. At 0.50 the model correctly flagged 182 of 2,540 subscribers, so recall was only 7.17%. See the [model comparison](../examples/evaluation.csv).

## Business interpretation

The score concentrates responses in a small segment, but misses many subscribers at a fixed threshold. A manager should assess the ranking at actual capacity and separately validate monetary estimates.

## Limitations

The historical sample comes from one market and contact policy. Training prevalence differs sharply from the test period. Scores are poorly calibrated and there is no causal control group. Five age-17 records remain in history. The prioritisation and budget screens only include adult records. Occupation and education may proxy sensitive characteristics. There is no consent register. This is a historical demonstration only. The logistic SHAP chart explains log-odds. Permutation and single-field replacements provide complementary checks.

## Future improvements

Test rolling time windows, validate current local data and recalibrate on a disjoint period. Evaluate incremental value through a consented randomised pilot.

## References

- [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) · [DOI](https://doi.org/10.24432/C5K306) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [Scikit-learn model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)

## Explaining the selected model

For logistic regression, linear_shap in src/scoring.py calculates exact interventional SHAP contributions on the log-odds scale using the [linear model formula](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html). Multiply each coefficient by the transformed feature value minus its mean over the 24,712 training rows. Sum the one-hot columns belonging to each original field and combine the two recency inputs. Adding the eight contributions to the mean training log-odds reconstructs the selected record’s decision score. The global chart averages absolute contributions over all 8,238 test records. The local chart shows signed contributions. This direct calculation needs no additional SHAP package. It assumes independent interventions and cannot establish causality.

XGBoost 3.0.5 was fitted with depths 2 and 4. Depth 2 won within that family and achieved 39.56% top-decile precision and 1.28× lift on the test period. Logistic regression remained the validation winner and achieved 63.23% and 2.05×. The SHAP test verified additivity for every held-out row.
