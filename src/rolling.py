"""Expanding-window logistic benchmark with independent training per time block."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from src.scoring import CAT, NUM, features, evaluate
from src.prepare import CSV


def rolling(df):
    x = features(df)
    y = df.y.eq("yes").astype(int)
    bounds = [int(len(df) * k / 10) for k in range(5, 11)]
    for a, b in zip(bounds, bounds[1:]):
        model = make_pipeline(
            ColumnTransformer(
                [
                    ("categories", OneHotEncoder(handle_unknown="ignore"), CAT),
                    ("scale", StandardScaler(), NUM),
                ]
            ),
            LogisticRegression(C=2, max_iter=500, random_state=42),
        )
        model.fit(x.iloc[:a], y.iloc[:a])
        scores = model.predict_proba(x.iloc[a:b])[:, 1]
        actual = y.iloc[a:b]
        stats = evaluate(actual, scores)
        yield dict(
            training_rows=a,
            test_rows=b - a,
            observed_rate=actual.mean(),
            mean_score=scores.mean(),
            calibration_gap=scores.mean() - actual.mean(),
            brier=np.mean((scores - actual.to_numpy()) ** 2),
            top_decile=stats["top10"],
        )


if __name__ == "__main__":
    print(
        pd.DataFrame(rolling(pd.read_csv(CSV, sep=";"))).to_csv(
            index=False, float_format="%.5f"
        ),
        end="",
    )
