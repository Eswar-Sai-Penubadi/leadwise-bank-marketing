import pytest, io, zipfile
import pandas as pd
import numpy as np
from src.prepare import CSV, MODEL, extract, validate, DB
from src.scoring import simulate, evaluate, features, periods, train


def test_budget():
    s = simulate([0.1, 0.9, 0.8], 4, 20, 100, 41, 0.5)
    assert (
        s["spend"] == 40
        and s["conversions"] == pytest.approx(1.7)
        and s["ROI"] == pytest.approx(3.25)
    )


def test_no_spend():
    assert simulate([0.01], 20, 10, 250, 0, 0)["ROI"] is None


def test_bad():
    with pytest.raises(ValueError):
        simulate([0.5], 100, -1, 1, 1, 0)


def test_wrong_csv():
    with pytest.raises(ValueError):
        validate(b"a;b\n1;2")


def test_nested():
    def zipped(name, data):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as f:
            f.writestr(name, data)
        return buf.getvalue()

    assert (
        extract(zipped("bank-additional.zip", zipped("folder/" + CSV.name, b"data")))
        == b"data"
    )


def test_metrics():
    m = evaluate(np.array([0, 1, 0, 1]), np.array([0.1, 0.2, 0.3, 0.95]))
    assert m["lift"] == 2 and m["FN"] == 1 and m["TP"] == 1


def test_order():
    assert periods(41188) == (24712, 32950)


def test_training_fixture():
    # Tiny unit-test fixture only, never used as campaign data.
    df = pd.DataFrame(
        dict(
            job=["a", "b"] * 100,
            education="basic",
            loan="no",
            housing="no",
            default="unknown",
            previous=0,
            pdays=999,
            poutcome="nonexistent",
            age=34,
            duration=500,
            y=["no", "yes"] * 100,
        )
    )
    assert not set(features(df)) & {
        "duration",
        "y",
        "campaign",
        "age",
        "month",
        "contact",
    }
    assert features(df).known_recency.sum() == 0
    m, leads, s, _ = train(df)
    assert (
        len(leads) == 40
        and m["split"] == [120, 40, 40]
        and len(s[s.period == "test"]) == 4
    )


@pytest.mark.skipif(not CSV.exists(), reason="original UCI file missing")
def test_release():
    import sqlite3

    df = validate(CSV.read_bytes())
    assert df.y.eq("yes").sum() == 4640
    with sqlite3.connect(DB) as con:
        assert con.execute("select count(*) from scores").fetchone()[0] == 8238
        assert con.execute("pragma integrity_check").fetchone()[0] == "ok"


def test_boosted_comparison():
    m = pd.read_csv(CSV.parents[2] / "reports/evaluation.csv")
    boosted = m.loc[m.model == "XGBoost"]
    assert len(boosted.loc[boosted.period == "validation"]) == 2
    assert len(boosted.loc[boosted.period == "test"]) == 1


def test_interventional_shap_all_holdout_rows():
    import joblib
    from src.scoring import linear_shap

    bundle = joblib.load(MODEL)
    x = features(validate(CSV.read_bytes()))
    model = bundle["model"]
    a, _, n = bundle["split"]
    test = x.iloc[-n:]
    base, terms = linear_shap(bundle, test)
    assert terms.shape == (8238, 8)
    assert base == pytest.approx(model.decision_function(x.iloc[:a]).mean())
    np.testing.assert_allclose(
        base + terms.sum(axis=1), model.decision_function(test), atol=1e-10
    )
