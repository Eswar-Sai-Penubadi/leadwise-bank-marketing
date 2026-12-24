import numpy as np
import pandas as pd
from src.rolling import rolling, CAT


def test_future_labels_cannot_change_earlier_scores():
    df = pd.DataFrame(
        dict(
            previous=[1, 2] * 100,
            pdays=999,
            y=["yes", "no"] * 100,
            **{name: "same" for name in CAT},
        )
    )
    before = list(rolling(df))
    df.loc[180:, "y"] = ["no", "yes"] * 10
    after = list(rolling(df))
    assert len(before) == 5
    assert all(
        a["training_rows"] + a["test_rows"] == b["training_rows"]
        for a, b in zip(before, before[1:])
    )
    assert np.allclose(
        [a["mean_score"] for a in before], [a["mean_score"] for a in after]
    )
    assert before[0]["brier"] == after[0]["brier"]
