# LeadWise | Term deposit lead scoring

[**Adjust the call budget**](https://eswar-sai-penubadi.github.io/Eswar-Sai-Penubadi/#leads) · [Download evaluation data](https://github.com/Eswar-Sai-Penubadi/leadwise-bank-marketing/releases/download/v1.0.0/evaluation.csv) · [Release v1.0.0](https://github.com/Eswar-Sai-Penubadi/leadwise-bank-marketing/releases/tag/v1.0.0)

Which customers would you call if you could reach only one in ten? LeadWise compares three ranking models on historical bank marketing records and lets you experiment with the cost and capacity of a calling campaign.

On the final 8,238 records, **521 of the 824 highest-ranked customers subscribed**. Their 63.23% subscription rate was 2.05 times the overall rate of 30.83%.

[Run locally](#run-locally) · [Dashboard walkthrough](#try-it) · [Source code](src/) · [Sample results](examples/)

![LeadWise dashboard showing the example results](screenshots/LeadWise.jpg)

## How the ranking performed

The models use 41,188 observations from the [UCI Bank Marketing dataset](https://doi.org/10.24432/C5K306) collected in Portugal from 2008 to 2010. The pipeline uses pre-call attributes and prior campaign history. It excludes the current call’s duration, which becomes available only after the call.

| Model | Validation top 10% response | Test top 10% response | Test lift |
| --- | ---: | ---: | ---: |
| Logistic regression, C = 2 | 20.15% | 63.23% | 2.05× |
| Random forest, minimum leaf size 40 | 18.08% | 36.29% | 1.18× |
| XGBoost, depth 2 | 17.23% | 39.56% | 1.28× |

The first 24,712 rows train the models. The next 8,238 select a model by response rate in the highest-scoring tenth. The final 8,238 measure performance after selection. A fixed seed resolves ties. [Full comparison](examples/evaluation.csv)

The winning model’s test ROC AUC was 0.580. Only 521 of 2,540 subscribers fell in its top tenth. The subscription rate shifted substantially over time, so campaign returns based on predicted probabilities are illustrative. Measuring additional sales would require a controlled campaign.

## When the response rate shifts

The [five-window backtest](examples/rolling.csv) refits logistic regression on a growing prefix of the original UCI records. Each following tenth is scored before its labels enter training. This retrospective diagnostic uses a fixed C of 2, selected in the original experiment.

| Window | Mean score | Actual response | Top tenth response |
| --- | ---: | ---: | ---: |
| 1 | 4.97% | 5.46% | 6.55% |
| 2 | 5.08% | 10.15% | 16.99% |
| 3 | 6.31% | 11.99% | 25.97% |
| 4 | 8.06% | 15.73% | 31.07% |
| 5 | 20.16% | 45.93% | 74.27% |

In the final window the ranking still separated likely subscribers, while the average score understated the observed rate by **25.77 percentage points**. A campaign budget based on raw probabilities would need recalibration and a fresh evaluation period. Run `python -m src.rolling` after data preparation.

## Run locally

Use Python 3.13 and [uv](https://docs.astral.sh/uv/). Run these commands from a terminal on macOS or Linux.

```bash
git clone https://github.com/Eswar-Sai-Penubadi/leadwise-bank-marketing.git
cd leadwise-bank-marketing
uv sync --locked
uv run --locked python -m src.prepare
uv run --locked python -m pytest -q
uv run --locked streamlit run app.py --server.port 8501
```

Open [127.0.0.1:8501](http://127.0.0.1:8501) and press Ctrl+C in the terminal when finished. On macOS, you can also run `./setup.command` and `./run.command` after cloning. Use `./run.command --stop` for a session started by the launcher.

The first preparation downloads the [official UCI archive](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip), validates the ordered CSV and trains the models. For offline data preparation, place the original archive at `data/raw/uci.zip` first. On macOS, XGBoost requires the OpenMP runtime. If it is missing, install `libomp` with Homebrew. The raw data, scores, SQLite database and trained model stay local.

## Try it

1. Open **Executive Overview** and compare the ranked curve with random selection at 824 contacts.
2. In **Campaign Budget Simulator**, keep capacity at 500, minimum probability at zero and cost at ₹30. Lowering the budget from ₹15,000 to ₹7,500 reduces the contact count from 500 to 250.
3. Open **Explainable AI** to inspect how individual fields contribute to the logistic model’s log-odds.

## Code and evidence

- [Preparation](src/prepare.py) checks the dataset and records the [training split](examples/run.json).
- [Scoring](src/scoring.py) implements feature selection, chronological evaluation, the campaign simulator and linear SHAP contributions.
- [Dashboard](app.py) and [display functions](src/ui.py) render the Streamlit views and charts.
- [Tests](tests/) cover the calculations and dashboard navigation. The [test report](docs/TEST_REPORT.md) records the original macOS run.
- [User guide](docs/USER_MANUAL.md) · [Architecture](docs/ARCHITECTURE.md) · [Project report](docs/PROJECT_REPORT.md) · [Data sources](docs/DATA_LICENSE.md)

Independent student project. The [MIT license](LICENSE) covers the code. Third-party data retains its original terms.

**Other banking projects** · [ReconcileIQ](https://github.com/Eswar-Sai-Penubadi/reconcileiq-invoice-reconciliation) · [CapitalFlow](https://github.com/Eswar-Sai-Penubadi/capitalflow-working-capital)
