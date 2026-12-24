"""Shared dashboard patterns, packaged separately with each project."""

from io import BytesIO
import pandas as pd
import streamlit as st
import plotly.express as px


def header(brand: str, pages: list[str], note: str, accent: str) -> str:
    st.set_page_config(page_title=brand, page_icon="📊", layout="wide")
    st.markdown(
        """<style>
    .block-container{max-width:1400px;padding-top:3rem;padding-bottom:2.5rem}
    h1,h2,h3{letter-spacing:-.035em;color:#102943}
    [data-testid=stSidebar]{border-right:1px solid #dce4eb}
    [data-testid=stMetric]{background:white;border:1px solid #dde6ee;border-radius:12px;padding:14px 18px;border-top:3px solid ACCENT;}
    [data-testid=stMetricValue]{font-size:clamp(1.15rem,2vw,1.85rem);font-weight:650;color:#112e4a}
    [data-testid=stSidebar] [role=radiogroup]{gap:.66rem}
    .wordmark{font-weight:780;font-size:1.52rem;letter-spacing:-.045em;color:#0f2b46}
    .wordmark b{background:ACCENT;color:white;padding:.32rem .54rem;margin-right:.5rem;border-radius:8px;font-size:1.08rem}
    .eyebrow{letter-spacing:.13em;font-weight:700;font-size:.73rem;color:ACCENT;text-transform:uppercase}
    </style>""".replace("ACCENT", accent),
        unsafe_allow_html=True,
    )
    with st.sidebar:
        st.markdown(
            f'<div class="wordmark"><b>{brand[0]}</b>{brand}</div>',
            unsafe_allow_html=True,
        )
        st.caption(note)
        st.divider()
        page = st.radio("Workspace", pages, label_visibility="collapsed")
        st.divider()
        st.caption("Independent student project · Local data only")
    st.markdown(
        f'<div class="eyebrow">{brand} &nbsp; / &nbsp; {pages.index(page) + 1:02} &nbsp; of &nbsp; {len(pages):02}</div>',
        unsafe_allow_html=True,
    )
    st.title(page)
    return page


def cards(**values):
    for col, (k, v) in zip(st.columns(len(values)), values.items()):
        col.metric(k.replace("_", " "), str(v))


def chart(df, x, y, title, kind="bar", **kw):
    if df.empty:
        st.info("No observations for these filters.")
        return
    fig = getattr(px, kind)(
        df,
        x=x,
        y=y,
        title=title,
        template="plotly_white",
        color_discrete_sequence=["#1766ad", "#00816f", "#c16b17", "#7656b3", "#a63c58"],
        **kw,
    )
    if kind == "line":
        fig.update_traces(mode="lines+markers")
    fig.update_layout(
        margin=dict(l=15, r=18, t=60, b=20),
        height=355,
        font=dict(color="#243e55"),
        legend=dict(orientation="h", y=-0.26),
        title_font_size=18,
        hovermode="closest",
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def safe(df):
    """Neutralise spreadsheet formula prefixes in free-text exports."""
    df = df.copy()
    for c in df.select_dtypes(include=["object", "string"]):
        df[c] = df[c].map(
            lambda x: "'" + x
            if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@"))
            else x
        )
    return df


def table(df, name):
    st.dataframe(
        df, hide_index=True, width="stretch", height=min(420, 40 + 35 * len(df))
    )
    st.download_button(
        "Download " + name.replace("_", " ") + " · CSV",
        safe(df).to_csv(index=False).encode("utf-8-sig"),
        name + ".csv",
        "text/csv",
    )


def book(**frames):
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for name, df in frames.items():
            safe(df).to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for col in sheet.columns:
                sheet.column_dimensions[col[0].column_letter].width = min(
                    50, max(14, max(len(str(cell.value)) for cell in col) + 3)
                )
    return out.getvalue()


def inr(value):
    if pd.isna(value):
        return "—"
    sign = "−" if value < 0 else ""
    whole, frac = f"{abs(value):.2f}".split(".")
    groups = [whole[-3:]]
    rest = whole[:-3]
    while rest:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]
    return sign + "₹" + ",".join(groups) + ("." + frac if frac != "00" else "")
