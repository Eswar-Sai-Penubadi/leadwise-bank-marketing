# LeadWise · relationship manager glossary

The score concentrates responses in a small segment, but misses many subscribers at a fixed threshold. A manager should assess the ranking at actual capacity and separately validate monetary estimates.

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

## Example

Logistic regression with C = 2 ranked first on validation. On the chronological test slice, the top 824 rows contained 521 subscriptions (63.23%) against 30.83% overall, or 2.05× lift. ROC-AUC was 0.580, average precision 0.431 and Brier error 0.262. At 0.50 the model correctly flagged 182 of 2,540 subscribers, so recall was only 7.17%. See the [model comparison](../examples/evaluation.csv).

The historical sample comes from one market and contact policy. Training prevalence differs sharply from the test period. Scores are poorly calibrated and there is no causal control group. Five age-17 records remain in history. The prioritisation and budget screens only include adult records. Occupation and education may proxy sensitive characteristics. There is no consent register. This is a historical demonstration only. The logistic SHAP chart explains log-odds. Permutation and single-field replacements provide complementary checks.
