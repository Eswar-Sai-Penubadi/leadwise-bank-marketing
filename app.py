"""LeadWise | historical targeting research."""

import sqlite3
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from sklearn.metrics import precision_recall_curve
from sklearn.calibration import calibration_curve
from src.ui import cards, chart, table, header, inr
from src.prepare import HOME, DB, MODEL, prepare, URL
from src.scoring import linear_shap, features, reasons, simulate, CAT

PAGES = [
    "Executive Overview",
    "Customer Analytics",
    "Exploratory Data Analysis",
    "Model Performance",
    "Customer Prioritisation",
    "Individual Customer Prediction",
    "Campaign Budget Simulator",
    "Explainable AI",
]
page = header("LeadWise", PAGES, "Term deposits · Portugal · 2008–10", "#1166aa")
idx = PAGES.index(page)
if not DB.exists() or not MODEL.exists():
    st.info(
        "Import the full UCI Bank Marketing release to unlock the historical dashboards. Training runs once."
    )
    st.link_button("Download the official archive", URL)
    upload = st.file_uploader(
        "UCI archive or bank-additional-full.csv", type=["zip", "csv"]
    )
    if st.button("Prepare and train", type="primary"):
        try:
            with st.spinner("Validating and comparing models…"):
                prepare(upload.getvalue() if upload else None, True)
            st.rerun()
        except Exception as error:
            st.error(
                f"Could not train. Check the original UCI file or connection. {error}"
            )
    st.stop()


@st.cache_resource
def load(stamp):
    with sqlite3.connect(DB) as db:
        return joblib.load(MODEL), *[
            pd.read_sql_query("select * from " + t, db)
            for t in ("campaign", "scores", "evaluation", "importance")
        ]


bundle, df, leads, metrics, imp = load(MODEL.stat().st_mtime_ns)
name = bundle["name"]
test = metrics.query("period=='test'").set_index("model")
sc = test.loc[name]
actual = df.y.eq("yes").astype(int)
hold = actual.iloc[-len(leads) :].to_numpy()
p = bundle["probabilities"][name]
obs = hold[leads.lead.to_numpy() - 1 - (len(df) - len(hold))]
st.sidebar.caption(f"Selected on validation · {name}")
if idx == 0:
    st.caption(
        "Out-of-time evaluation  /  latest 20% of records  /  retrospective only"
    )
    cards(
        Test_records=f"{len(p):,}",
        Subscription_rate=f"{hold.mean():.1%}",
        Top_decile=f"{sc.top10:.1%}",
        Lift=f"{sc.lift:.2f}×",
    )
    curve = pd.DataFrame(
        {
            "Calls": np.arange(1, len(p) + 1),
            "Prioritised": obs.cumsum(),
            "Random expectation": np.arange(1, len(p) + 1) * hold.mean(),
        }
    )
    chart(
        curve.iloc[::10],
        "Calls",
        ["Prioritised", "Random expectation"],
        "Subscriptions captured as call capacity increases",
        "line",
    )
    st.info(
        f"The first {int(np.ceil(len(p) / 10)):,} ranked contacts have a {sc.top10:.1%} observed response. Random selection averages {hold.mean():.1%}. This comparison cannot establish a causal effect."
    )
    table(test.reset_index().round(4), "holdout_results")
elif idx in (1, 2):
    low, high = st.slider(
        "Customer age",
        int(df.age.min()),
        int(df.age.max()),
        (int(df.age.min()), int(df.age.max())),
    )
    group = st.multiselect("Filter occupations", sorted(df.job.unique()))
    sub = df[df.age.between(low, high) & df.job.isin(group or df.job.unique())].copy()
    if sub.empty:
        st.warning("No records. Widen the age range.")
        st.stop()
    sub["subscribed"] = sub.y.eq("yes").astype(int)
    sub["age band"] = pd.cut(sub.age, [0, 24, 34, 44, 54, 64, 120]).astype(str)
    sub["attempts"] = sub.campaign.clip(upper=8).astype(str).replace("8", "8+")
    col = st.selectbox(
        "Break down by",
        ["age band", "job", "education", "housing", "loan", "default", "y"]
        if idx == 1
        else ["poutcome", "contact", "month", "day_of_week", "attempts", "job"],
    )
    agg = sub.groupby(col).subscribed.agg(["size", "sum", "mean"]).reset_index()
    agg.columns = [col, "Records", "Subscriptions", "Response"]
    cards(
        Records=f"{len(sub):,}",
        Subscribed=f"{sub.subscribed.mean():.1%}",
        Duplicate_rows=f"{sub.duplicated().sum():,}",
    )
    chart(
        agg,
        col,
        "Records" if col == "y" else "Response",
        "Frequency of outcomes"
        if col == "y"
        else "Observed response fraction by " + col,
    )
    r = agg.loc[agg.Records.idxmax()]
    st.write(
        f"The largest group, {r[col]}, accounts for {r.Records:,} records. Compare group sizes before interpreting rates."
    )
    table(agg, "segment_summary")
    if idx == 2:
        pivot = sub.pivot_table(
            index="job", columns="contact", values="subscribed", aggfunc="mean"
        )
        st.subheader("Response by occupation and channel")
        st.dataframe((100 * pivot).round(2))
        st.caption("Response in percent")
        st.caption(
            "Groups reflect historical selection. Repeated feature rows may be different people. Unknown categories are retained."
        )
        table(
            pd.read_csv(HOME / "reports/quality.csv", index_col=0)
            .rename_axis("Field")
            .reset_index(),
            "source_quality",
        )
elif idx == 3:
    st.write(
        "Selection uses validation precision in the top tenth, then average precision and Brier score. PR_AUC uses average precision. The trapezoid column interpolates endpoints and can overstate performance for tied scores. Threshold metrics use 0.50."
    )
    table(metrics.round(5), "model_comparison")
    m = st.selectbox(
        "Diagnostic model", list(test.index), index=list(test.index).index(name)
    )
    q = bundle["probabilities"][m]
    pr, re, _ = precision_recall_curve(hold, q)
    frac, avg = calibration_curve(hold, q, n_bins=10, strategy="quantile")
    c1, c2 = st.columns(2)
    with c1:
        chart(
            pd.DataFrame({"Recall": re, "Precision": pr}),
            "Recall",
            "Precision",
            "Precision–recall",
            "line",
        )
    with c2:
        chart(
            pd.DataFrame({"Predicted": avg, "Observed": frac, "Ideal": avg}),
            "Predicted",
            ["Observed", "Ideal"],
            "Calibration by score bin",
            "line",
        )
    st.dataframe(
        pd.DataFrame(
            test.loc[m, ["TN", "FP", "FN", "TP"]].values.reshape(2, 2),
            index=["Actual no", "Actual yes"],
            columns=["Predict no", "Predict yes"],
        )
    )
    st.caption(
        "A shift in the base rate can make a good ranking poorly calibrated. Inspect the observed vs ideal line before budgeting."
    )
elif idx == 4:
    obs = obs[leads.age.ge(18).to_numpy()]
    leads = leads.loc[leads.age.ge(18)]
    st.caption("Adult records only · historical demonstration")
    n = st.slider("Contact capacity", 1, len(leads), min(500, len(leads)))
    planned = leads.head(n)
    cards(
        Selected=n,
        Observed_yes=int(obs[:n].sum()),
        Random_expected=f"{n * obs.mean():.1f}",
        Observed_lift=f"{obs[:n].mean() / obs.mean():.2f}×",
    )
    st.caption(
        "Lead numbers are historical row numbers. The reason compares one field with its most frequent training value."
    )
    table(planned, "ranked_leads")
elif idx == 5:
    number = st.number_input(
        "Historical row number",
        int(leads.lead.min()),
        int(leads.lead.max()),
        int(leads.lead.iloc[0]),
    )
    sample = df.iloc[[number - 1]].copy()
    if st.toggle("Explore an alternative profile"):
        for c in CAT:
            options = sorted(df[c].unique())
            sample[c] = st.selectbox(c, options, index=options.index(sample[c].iat[0]))
        sample["previous"] = st.number_input(
            "Previous contacts", 0, 50, int(sample.previous.iloc[0])
        )
        sample["pdays"] = st.number_input(
            "Days since earlier campaign (999 if unavailable)",
            0,
            999,
            int(sample.pdays.iloc[0]),
        )
    xx = features(sample)
    desc, delta = reasons(bundle, xx)
    st.metric("Estimated probability", f"{bundle['model'].predict_proba(xx)[0, 1]:.1%}")
    st.write("Largest change against a typical field · " + desc[0])
    st.dataframe(xx, hide_index=True)
    if name == "Logistic":
        base, phi = linear_shap(bundle, xx)
        contribution = phi.iloc[0].sort_values()
        st.subheader("What moved this score?")
        st.caption(
            f"Training baseline {base:+.3f} plus the contributions below gives {base + contribution.sum():+.3f} in log-odds. Positive bars raise the model score. This explains an association, not a causal effect."
        )
        chart(
            contribution.rename_axis("Field").reset_index(name="Log-odds"),
            "Field",
            "Log-odds",
            "Interventional SHAP · contribution by field",
        )
    chart(
        (100 * delta.T).reset_index().set_axis(["Feature", "Change"], axis=1),
        "Feature",
        "Change",
        "Score difference in percentage points",
    )
    st.caption(
        "Each field is replaced separately. Differences need not add up. Some substitutions can be unrealistic."
    )
elif idx == 6:
    p = leads.loc[leads.age.ge(18), "probability"].to_numpy()
    st.caption("Adult records only")
    st.warning(
        "Illustrative rupee assumptions for historical Portuguese records. Scores may be miscalibrated."
    )
    a, b = st.columns(2)
    n = a.slider("Contact capacity", 1, len(p), min(500, len(p)))
    cost = a.number_input("Cost per contact · ₹", 0, 10000, 30)
    value = b.number_input(
        "Net contribution before contact cost per conversion · ₹", 0, 1000000, 800
    )
    budget = b.number_input("Maximum spend · ₹", 0, 10000000, 15000)
    cut = st.slider("Minimum probability", 0.0, 1.0, 0.0, 0.01)
    s = simulate(p, n, cost, value, budget, cut)
    cards(
        Contacts=s["contacts"],
        Expected=f"{s['conversions']:.1f}",
        Random_expected=f"{s['random']:.1f}",
        Estimated_lift=f"{s['lift']:.2f}×" if s["lift"] is not None else "—",
    )
    cards(
        Spend=inr(s["spend"]),
        Value=inr(s["gross"]),
        CPA=inr(s["CPA"]),
        ROI=f"{s['ROI']:.1%}" if s["ROI"] is not None else "—",
    )
    table(pd.DataFrame([s]), "simulation")
else:
    chart(
        imp,
        "feature",
        "AP decrease",
        "Loss of validation average precision after shuffling",
    )
    st.write(
        "A larger drop suggests greater dependence on that field. Correlated fields can mask one another."
    )
    audit = leads.copy()
    audit["chosen"] = np.arange(len(leads)) < int(np.ceil(0.1 * len(leads)))
    audit["actual"] = obs
    audit["age band"] = pd.cut(audit.age, [0, 29, 49, 64, 120]).astype(str)
    table(
        audit.groupby("age band")[["chosen", "probability", "actual"]]
        .mean()
        .reset_index(),
        "age_audit",
    )
    st.warning(
        "Age and marital status are excluded from scoring. Occupation, education and prior targeting can still create unequal reach. Review consent, subgroup errors and current local data before any operational use."
    )
    if name == "Logistic":
        _, phi = linear_shap(bundle, features(df.iloc[-len(leads) :]))
        ranking = phi.abs().mean().sort_values(ascending=False)
        chart(
            ranking.rename_axis("Field").reset_index(name="Mean impact"),
            "Field",
            "Mean impact",
            "Mean absolute SHAP · holdout log-odds",
        )
        st.caption(
            "These values measure the average size of each field’s contribution relative to the training mean. Correlated inputs can share information. See Individual Customer Prediction for the signed breakdown."
        )
