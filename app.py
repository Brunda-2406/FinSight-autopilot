from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finsight.config import OUTPUT_DIR, SAMPLE_DIR, ensure_output_dirs
from finsight.pipeline import run_pipeline


st.set_page_config(page_title="FinSight Autopilot", page_icon="💰", layout="wide")
ensure_output_dirs()


if "pipeline_outputs" not in st.session_state:
    st.session_state.pipeline_outputs = None
if "agent_status" not in st.session_state:
    st.session_state.agent_status = []


st.title("FinSight Autopilot")
st.caption("Autonomous Personal Finance Intelligence Pipeline")


with st.sidebar:
    st.header("Input")
    uploaded_files = st.file_uploader(
        "Upload datasets (CSV, JSON, PDF, XLSX, Parquet, TSV)",
        type=["csv", "json", "pdf", "xlsx", "xls", "parquet", "tsv", "txt"],
        accept_multiple_files=True,
    )
    run_clicked = st.button("Run 6-Agent Pipeline", type="primary", use_container_width=True)

    st.divider()
    st.subheader("Settings")
    retries = st.slider("Retries per agent", min_value=0, max_value=5, value=2)


progress_placeholder = st.empty()
status_placeholder = st.empty()


def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _monthly_spend_from_eda(eda_summary: dict) -> pd.DataFrame:
    monthly_totals = eda_summary.get("monthly_totals", {})
    month_set: set[str] = set()
    for values in monthly_totals.values():
        month_set.update(values.keys())

    rows: list[dict[str, object]] = []
    for month in sorted(month_set):
        total_spend = 0.0
        for category, values in monthly_totals.items():
            if category == "Income":
                continue
            total_spend += float(values.get(month, 0.0))
        rows.append({"month": month, "spend": round(total_spend, 2)})

    return pd.DataFrame(rows)


if run_clicked:
    upload_paths: list[str] = []

    if uploaded_files:
        upload_dir = SAMPLE_DIR / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        for file in uploaded_files:
            file_path = upload_dir / file.name
            file_path.write_bytes(file.read())
            upload_paths.append(str(file_path))

    st.session_state.agent_status = []

    progress_bar = progress_placeholder.progress(0)

    def callback(step_idx: int, total_steps: int, name: str, status: str, detail: str) -> None:
        if status == "success":
            value = int((step_idx / total_steps) * 100)
        else:
            value = int(((step_idx - 1) / total_steps) * 100)
        progress_bar.progress(max(0, min(100, value)))
        status_placeholder.info(f"{name}: {status} ({detail})")
        st.session_state.agent_status.append(
            {
                "agent": name,
                "status": status,
                "detail": detail,
            }
        )

    with st.spinner("Running full autonomous pipeline..."):
        try:
            outputs = run_pipeline(input_files=upload_paths, retries=retries, callback=callback)
            st.session_state.pipeline_outputs = outputs
            progress_bar.progress(100)
            status_placeholder.success("Pipeline complete.")
        except Exception as exc:
            status_placeholder.error(f"Pipeline failed: {exc}")


outputs = st.session_state.pipeline_outputs
if outputs:
    transactions_df = pd.read_parquet(outputs["transactions"])
    clean_df = pd.read_parquet(outputs["clean_data"])
    eda_summary = _load_json(outputs["eda_summary"])
    risk_score = _load_json(outputs["risk_score"])
    forecast = _load_json(outputs["forecast"])
    insights = _load_json(outputs["insights"])

    metrics = st.columns(4)
    summary_stats = eda_summary.get("summary_stats", {})
    metrics[0].metric("Total Income", f"₹{summary_stats.get('total_income', 0):,.2f}")
    metrics[1].metric("Total Expense", f"₹{summary_stats.get('total_expense', 0):,.2f}")
    metrics[2].metric("Savings Rate", f"{risk_score.get('savings_rate', 0) * 100:.1f}%")
    metrics[3].metric("Risk Score", f"{risk_score.get('score', 0)} ({risk_score.get('label', 'N/A')})")

    st.subheader("Agent Progress Log")
    if st.session_state.agent_status:
        st.dataframe(pd.DataFrame(st.session_state.agent_status), use_container_width=True)

    st.subheader("Raw Transactions")
    st.dataframe(transactions_df.head(200), use_container_width=True)

    st.subheader("Category Table")
    category_table = (
        clean_df.assign(expense=clean_df["amount"].where(clean_df["amount"] < 0, 0).abs())
        .groupby("category", as_index=False)["expense"]
        .sum()
        .rename(columns={"expense": "total_spend"})
        .sort_values("total_spend", ascending=False)
    )
    st.dataframe(category_table, use_container_width=True)

    bar_fig = px.bar(
        category_table,
        x="category",
        y="total_spend",
        title="Spending Breakdown by Category",
        color="category",
    )
    st.plotly_chart(bar_fig, use_container_width=True)

    trend_df = _monthly_spend_from_eda(eda_summary)
    trend_fig = px.line(
        trend_df,
        x="month",
        y="spend",
        markers=True,
        title="Monthly Spend Trend",
    )
    st.plotly_chart(trend_fig, use_container_width=True)

    if st.toggle("Show month-over-month comparison"):
        mom_df = trend_df.copy()
        mom_df["pct_change"] = mom_df["spend"].pct_change().fillna(0) * 100
        st.dataframe(mom_df, use_container_width=True)

    st.subheader("Risk Gauge")
    gauge_fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(risk_score.get("score", 0)),
            title={"text": f"{risk_score.get('label', 'Risk')}"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#0B3D91"},
                "steps": [
                    {"range": [0, 30], "color": "#C8E6C9"},
                    {"range": [30, 60], "color": "#FFF9C4"},
                    {"range": [60, 100], "color": "#FFCDD2"},
                ],
            },
        )
    )
    st.plotly_chart(gauge_fig, use_container_width=True)

    st.subheader("Forecast")
    forecast_df = pd.DataFrame(
        [
            {"category": category, "predicted": amount}
            for category, amount in forecast.get("next_month", {}).items()
        ]
    )

    current_map = {}
    monthly_totals = eda_summary.get("monthly_totals", {})
    for category, month_map in monthly_totals.items():
        if not month_map or category == "Income":
            continue
        current_map[category] = float(month_map[sorted(month_map.keys())[-1]])

    forecast_df["current"] = forecast_df["category"].map(current_map).fillna(0.0)
    warning_categories = {item["category"] for item in forecast.get("warnings", [])}
    forecast_df["warning"] = forecast_df["category"].apply(lambda x: "Yes" if x in warning_categories else "No")
    st.dataframe(forecast_df, use_container_width=True)

    compare_df = forecast_df.melt(id_vars=["category", "warning"], value_vars=["current", "predicted"])
    forecast_fig = px.bar(
        compare_df,
        x="category",
        y="value",
        color="variable",
        barmode="group",
        title="Current vs Predicted Spend",
    )
    st.plotly_chart(forecast_fig, use_container_width=True)

    st.subheader("Natural Language Insights")
    for paragraph in insights.get("summary_paragraphs", []):
        st.write(paragraph)

    st.markdown("### Top 3 Recommendations")
    for rec in insights.get("recommendations", []):
        st.write(f"- {rec.get('recommendation', '')} (Estimated savings: ₹{rec.get('estimated_savings', 0):,.2f})")

    report_path = Path(outputs["report"])
    if report_path.exists():
        st.download_button(
            label="Download PDF Report",
            data=report_path.read_bytes(),
            file_name=report_path.name,
            mime="application/pdf",
        )

    st.subheader("Generated Charts")
    chart_columns = st.columns(3)
    for idx, chart_name in enumerate(["spending_bar.png", "trend_line.png", "correlation_heatmap.png"]):
        chart_path = OUTPUT_DIR / "charts" / chart_name
        if chart_path.exists():
            chart_columns[idx % 3].image(str(chart_path), caption=chart_name)
else:
    st.info("Upload files and run the pipeline to generate insights. If no file is uploaded, synthetic data is generated automatically.")
