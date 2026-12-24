"""Chronological, pre-contact modelling and counterfactual diagnostics."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
    brier_score_loss,
    confusion_matrix,
)
from sklearn.inspection import permutation_importance

SEED = 42
CAT = "job education housing loan default poutcome".split()
NUM = ["previous", "known_recency", "recency_days"]


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """Do not assume the last call date or revised economic releases are known."""
    f = frame[CAT + ["previous"]].copy()
    f["known_recency"] = frame.pdays.ne(999).astype(int)
    f["recency_days"] = frame.pdays.replace(999, 0)
    return f


def periods(n: int):
    return int(n * 0.6), int(n * 0.8)


def evaluate(y, p):
    labels = p >= 0.5
    top = np.lexsort((np.random.default_rng(SEED).random(len(p)), -p))[
        : int(np.ceil(len(p) * 0.1))
    ]
    positive = float(np.mean(y))
    precision, recall, _ = precision_recall_curve(y, p)
    rate = float(np.asarray(y)[top].mean())
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    return dict(
        accuracy=accuracy_score(y, labels),
        precision=precision_score(y, labels, zero_division=0),
        recall=recall_score(y, labels, zero_division=0),
        F1=f1_score(y, labels, zero_division=0),
        ROC_AUC=roc_auc_score(y, p) if 0 < positive < 1 else np.nan,
        PR_AUC=average_precision_score(y, p),
        trapezoid=auc(recall, precision),
        Brier=brier_score_loss(y, p),
        top10=rate,
        lift=rate / positive if positive else np.nan,
        base_rate=positive,
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp,
    )


def candidates():
    yield "Dummy", "prior", DummyClassifier(strategy="prior")
    for c in [0.2, 2]:
        yield (
            "Logistic",
            f"C={c}",
            LogisticRegression(C=c, max_iter=500, random_state=SEED),
        )
    for leaf in [12, 40]:
        yield (
            "Random forest",
            f"leaf={leaf}",
            RandomForestClassifier(
                n_estimators=100, min_samples_leaf=leaf, random_state=SEED, n_jobs=1
            ),
        )
    from xgboost import XGBClassifier

    for depth in [2, 4]:
        yield (
            "XGBoost",
            f"depth={depth}",
            XGBClassifier(
                n_estimators=85,
                max_depth=depth,
                learning_rate=0.08,
                random_state=SEED,
                n_jobs=1,
            ),
        )


def train(df):
    x = features(df)
    y = df.y.eq("yes").astype(int)
    a, b = periods(len(x))
    all_runs = []
    finalists = {}
    for name, setting, estimator in candidates():
        pre = ColumnTransformer(
            [
                (
                    "category",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    CAT,
                ),
                ("numeric", StandardScaler(), NUM),
            ]
        )
        pipe = make_pipeline(pre, estimator).fit(x[:a], y[:a])
        prob = pipe.predict_proba(x[a:b])[:, 1]
        scores = evaluate(y[a:b], prob)
        all_runs.append(
            dict(model=name, setting=setting, period="validation", **scores)
        )
        key = (scores["top10"], scores["PR_AUC"], -scores["Brier"])
        if name not in finalists or key > finalists[name][0]:
            finalists[name] = (key, pipe, setting)
    winner = max((n for n in finalists if n != "Dummy"), key=lambda n: finalists[n][0])
    pipe = finalists[winner][1]
    # Holdout reporting happens only after the selection is fixed.
    predictions = {}
    for n, (_, m, s) in finalists.items():
        predictions[n] = m.predict_proba(x[b:])[:, 1]
        all_runs.append(
            dict(model=n, setting=s, period="test", **evaluate(y[b:], predictions[n]))
        )
    imp = permutation_importance(
        pipe,
        x[a:b],
        y[a:b],
        scoring="average_precision",
        n_repeats=3,
        random_state=SEED,
    )
    importance = pd.DataFrame(
        {
            "feature": x.columns,
            "AP decrease": imp.importances_mean,
            "std": imp.importances_std,
        }
    ).sort_values("AP decrease", ascending=False)
    reference = x[:a].mode().iloc[0].to_dict()
    bundle = dict(
        name=winner,
        model=pipe,
        split=[a, b - a, len(x) - b],
        reference=reference,
        probabilities=predictions,
        training_mean=pipe[0].transform(x[:a]).mean(axis=0)
        if winner == "Logistic"
        else None,
    )
    leads = df.iloc[b:][
        ["age", "job", "education", "housing", "loan", "poutcome"]
    ].copy()
    leads["lead"] = leads.index + 1
    leads["probability"] = predictions[winner]
    leads["reason"] = reasons(bundle, x[b:])[0]
    return (
        bundle,
        leads.iloc[
            np.lexsort(
                (
                    np.random.default_rng(SEED).random(len(leads)),
                    -leads.probability.to_numpy(),
                )
            )
        ],
        pd.DataFrame(all_runs),
        importance,
    )


def reasons(bundle, x):
    """Compare each field to a fixed training reference. Keep recency fields together."""
    model = bundle["model"]
    p = model.predict_proba(x)[:, 1]
    effects = {}
    for col in CAT + ["previous", "recency_days"]:
        changed = x.copy()
        group = [col, "known_recency"] if col == "recency_days" else [col]
        for c in group:
            changed[c] = bundle["reference"][c]
        effects[col] = p - model.predict_proba(changed)[:, 1]
    delta = pd.DataFrame(effects, index=x.index)
    best = delta.abs().idxmax(axis=1)
    descriptions = [
        f"{c} = {x.at[i, c]} ({100 * delta.at[i, c]:+.2f} pp vs typical)"
        if abs(delta.at[i, c]) > 1e-8
        else "No material change vs typical fields"
        for i, c in best.items()
    ]
    return descriptions, delta


def simulate(probs, count, cost, value, budget, threshold):
    if min(count, cost, value, budget) < 0 or not 0 <= threshold <= 1:
        raise ValueError("Check planning assumptions.")
    p = np.asarray(probs)
    n = min(count, int(budget // cost) if cost else count)
    chosen = np.sort(p[p >= threshold])[::-1][:n]
    spend = len(chosen) * cost
    conversions = float(chosen.sum())
    gross = conversions * value
    return dict(
        contacts=len(chosen),
        conversions=conversions,
        spend=spend,
        CPA=spend / conversions if conversions else None,
        gross=gross,
        ROI=(gross - spend) / spend if spend else None,
        random=len(chosen) * p.mean() if p.size else 0,
        lift=chosen.mean() / p.mean() if chosen.size and p.mean() > 0 else None,
    )


def linear_shap(bundle, x):
    """Exact interventional SHAP for a logistic decision function, in log-odds."""
    if bundle["name"] != "Logistic":
        raise ValueError("Linear decomposition requires the logistic winner.")
    transform, classifier = bundle["model"].steps[0][1], bundle["model"].steps[1][1]
    mean = bundle["training_mean"]
    beta = classifier.coef_[0]
    base = float(classifier.intercept_[0] + mean @ beta)
    phi = (transform.transform(x) - mean) * beta
    # Combine each one-hot block and the two recency columns into source fields.
    parts = {}
    start = 0
    for label, levels in zip(
        CAT, transform.named_transformers_["category"].categories_
    ):
        end = start + len(levels)
        parts[label] = phi[:, start:end].sum(axis=1)
        start = end
    parts["previous"] = phi[:, start]
    parts["recency"] = phi[:, start + 1 :].sum(axis=1)
    return base, pd.DataFrame(parts, index=x.index)
