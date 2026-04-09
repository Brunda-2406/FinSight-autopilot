from __future__ import annotations

import html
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


st.set_page_config(page_title="FinSight Autopilot", page_icon="FA", layout="wide")
ensure_output_dirs()


if "pipeline_outputs" not in st.session_state:
    st.session_state.pipeline_outputs = None
if "agent_status" not in st.session_state:
    st.session_state.agent_status = []
if "last_investment_upload_name" not in st.session_state:
    st.session_state.last_investment_upload_name = None


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;700&family=Manrope:wght@400;600;700&display=swap');

        :root {
            --bg-a: #fff7f0;
            --bg-b: #ffd9c6;
            --ink: #2d1b14;
            --muted: #704437;
            --line: #d89d86;
            --surface: #fffaf7;
            --navy: #7a1f3a;
            --teal: #e76f51;
            --amber: #f4a261;
        }

        html, body, [data-testid="stAppViewContainer"] {
            background: radial-gradient(1200px 520px at 5% -8%, #ffc9a9 0%, transparent 62%),
                        radial-gradient(900px 520px at 100% 0%, #ffd8b8 0%, transparent 56%),
                        linear-gradient(180deg, var(--bg-a) 0%, var(--bg-b) 100%);
            color: var(--ink);
            font-family: 'Manrope', sans-serif;
        }

        h1, h2, h3, .hero-title, .panel-title {
            font-family: 'Sora', sans-serif !important;
            letter-spacing: -0.02em;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #fff0e5 0%, #ffd6bf 100%);
            border-right: 2px solid var(--line);
        }

        .hero {
            border: 2px solid var(--line);
            background:
                radial-gradient(640px 220px at 7% 0%, rgba(231, 111, 81, 0.26) 0%, transparent 58%),
                radial-gradient(620px 240px at 100% 0%, rgba(244, 162, 97, 0.26) 0%, transparent 58%),
                linear-gradient(135deg, #fffefc 0%, #ffe9db 100%);
            border-radius: 20px;
            padding: 22px 22px 18px 22px;
            margin-bottom: 14px;
            box-shadow: 0 18px 38px rgba(17, 36, 63, 0.14);
            animation: riseIn 520ms ease;
        }

        .hero-title {
            margin: 0;
            font-size: 2.1rem;
            color: var(--navy);
        }

        .hero-sub {
            margin-top: 8px;
            color: var(--muted);
            font-size: 0.98rem;
            max-width: 980px;
        }

        .chip-row {
            display: flex;
            gap: 10px;
            margin-top: 14px;
            flex-wrap: wrap;
        }

        .chip {
            border: 2px solid #e4ab92;
            border-radius: 999px;
            padding: 6px 11px;
            font-size: 0.77rem;
            background: rgba(255,255,255,0.98);
            color: #7a2c22;
            font-weight: 700;
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 10px;
            margin-bottom: 14px;
        }

        .kpi-card {
            background: var(--surface);
            border: 2px solid #dea58f;
            border-radius: 14px;
            padding: 10px 12px;
            box-shadow: 0 10px 20px rgba(20, 37, 59, 0.12);
            min-height: 96px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            position: relative;
            overflow: hidden;
            transition: transform 180ms ease, box-shadow 180ms ease;
        }

        .kpi-card::before {
            content: "";
            position: absolute;
            left: 0;
            top: 0;
            height: 100%;
            width: 6px;
            background: linear-gradient(180deg, #e76f51 0%, #7a1f3a 100%);
            opacity: 0.95;
        }

        .kpi-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 16px 28px rgba(20, 37, 59, 0.16);
        }

        .kpi-label {
            font-size: 0.73rem;
            color: #7a3b2d;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            font-weight: 700;
        }

        .kpi-value {
            font-family: 'Sora', sans-serif;
            font-size: 1.18rem;
            color: #7a1f3a;
            margin-top: 4px;
            line-height: 1.25;
        }

        .panel-header {
            background: linear-gradient(135deg, #fffaf5 0%, #ffe8d9 100%);
            border: 2px solid #dca189;
            border-radius: 14px;
            padding: 10px 12px;
            margin-bottom: 10px;
            box-shadow: 0 8px 16px rgba(20, 37, 59, 0.09);
        }

        .panel {
            background: var(--surface);
            border: 2px solid var(--line);
            border-radius: 14px;
            padding: 12px 14px;
            box-shadow: 0 8px 16px rgba(20, 37, 59, 0.08);
        }

        .panel-title {
            margin: 0 0 2px 0;
            font-size: 1.08rem;
            color: #6f2437;
            font-weight: 700;
        }

        .panel-sub {
            margin: 0 0 10px 0;
            color: var(--muted);
            font-size: 0.86rem;
            font-weight: 600;
        }

        .timeline {
            display: grid;
            gap: 8px;
        }

        .timeline-item {
            border: 2px solid #e2af96;
            border-radius: 11px;
            padding: 8px 10px;
            background: #fff;
            transition: transform 160ms ease;
        }

        .timeline-item:hover {
            transform: translateX(3px);
        }

        .timeline-item.success { border-left: 4px solid #2f855a; }
        .timeline-item.failed { border-left: 4px solid #c62828; }
        .timeline-item.running, .timeline-item.retrying { border-left: 4px solid #f57c00; }

        .timeline-agent {
            font-weight: 700;
            color: #6a2a21;
            font-size: 0.9rem;
        }

        .timeline-detail {
            color: var(--muted);
            font-size: 0.8rem;
            margin-top: 2px;
        }

        .action-card {
            border: 2px solid #e0ad94;
            border-radius: 10px;
            padding: 8px 10px;
            background: #ffffff;
            margin-bottom: 8px;
            transition: transform 160ms ease, box-shadow 160ms ease;
        }

        .action-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 18px rgba(20, 37, 59, 0.12);
        }

        .action-number {
            display: inline-flex;
            width: 22px;
            height: 22px;
            align-items: center;
            justify-content: center;
            border-radius: 999px;
            background: #7a1f3a;
            color: #ffffff;
            font-size: 0.75rem;
            font-weight: 700;
            margin-right: 8px;
        }

        .empty-shell {
            border: 2px dashed #d89d86;
            background: rgba(255,255,255,0.75);
            border-radius: 15px;
            padding: 18px;
        }

        .empty-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
            margin-top: 12px;
        }

        .empty-card {
            border: 2px solid #dfb099;
            border-radius: 12px;
            background: #fff;
            padding: 12px;
        }

        .pill {
            display: inline-block;
            border-radius: 999px;
            padding: 4px 9px;
            border: 1px solid #d89d86;
            font-size: 0.74rem;
            font-weight: 700;
            margin-right: 6px;
        }

        .pill.ok { background: #b6e7c9; color: #0f5132; }
        .pill.warn { background: #ffd3a1; color: #7c2d12; }
        .pill.bad { background: #ffb4a9; color: #7f1d1d; }

        .section-card {
            background: rgba(255,255,255,0.96);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 14px;
        }

        .signal-ribbon {
            border: 2px solid #dca189;
            border-radius: 12px;
            background: linear-gradient(135deg, #fff9f5 0%, #ffe8db 100%);
            box-shadow: 0 10px 18px rgba(20, 37, 59, 0.1);
            padding: 10px 12px;
            margin: 0 0 12px 0;
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }

        .signal-chip {
            border-radius: 999px;
            padding: 6px 10px;
            font-size: 0.78rem;
            font-weight: 700;
            border: 1px solid #d89d86;
            background: #fff;
            color: #5f2a1f;
        }

        .signal-chip.good {
            background: #d7f0df;
            color: #14532d;
            border-color: #9ed8ae;
        }

        .signal-chip.warn {
            background: #ffe3bf;
            color: #7c2d12;
            border-color: #e7b58d;
        }

        .signal-chip.bad {
            background: #ffd0c9;
            color: #7f1d1d;
            border-color: #e7a79a;
        }

        .insight-grid {
            display: grid;
            grid-template-columns: repeat(1, minmax(0, 1fr));
            gap: 8px;
            margin-bottom: 8px;
        }

        .insight-card {
            border: 2px solid #dfa88f;
            border-radius: 12px;
            background: #fffaf6;
            padding: 10px 12px;
            box-shadow: 0 8px 14px rgba(20, 37, 59, 0.08);
        }

        .insight-head {
            font-size: 0.73rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #7a1f3a;
            margin-bottom: 5px;
        }

        .insight-text {
            color: #5f2a1f;
            font-size: 0.93rem;
            line-height: 1.45;
        }

        .block-note {
            color: var(--muted);
            font-size: 0.86rem;
            margin: 2px 0 10px 0;
        }

        [data-testid="stTabs"] button {
            border-radius: 12px !important;
            border: 1px solid #dba58d !important;
            background: #fff6ef !important;
            color: #6a2a21 !important;
            font-weight: 700 !important;
            transition: all 160ms ease !important;
        }

        [data-testid="stTabs"] button:hover {
            background: #ffe7d7 !important;
            transform: translateY(-1px);
        }

        [data-testid="stTabs"] button[aria-selected="true"] {
            background: linear-gradient(135deg, #e76f51 0%, #7a1f3a 100%) !important;
            color: #fff !important;
            border-color: #7a1f3a !important;
        }

        .stButton > button,
        .stDownloadButton > button {
            border: 1px solid #7a1f3a !important;
            background: linear-gradient(135deg, #f4a261 0%, #e76f51 100%) !important;
            color: #31140f !important;
            font-weight: 700 !important;
            border-radius: 12px !important;
            box-shadow: 0 8px 14px rgba(122, 31, 58, 0.2) !important;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 20px rgba(122, 31, 58, 0.26) !important;
        }

        [data-testid="stDataFrame"] {
            border: 2px solid #d9a18b;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 8px 14px rgba(20, 37, 59, 0.08);
        }

        @keyframes riseIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @media (max-width: 1260px) {
            .kpi-grid {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
            .empty-grid {
                grid-template-columns: repeat(1, minmax(0, 1fr));
            }
            .signal-ribbon {
                padding: 9px;
            }
        }

        @media (max-width: 760px) {
            .kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .hero-title {
                font-size: 1.55rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _header_block() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1 class="hero-title">FinSight Autopilot</h1>
            <div class="hero-sub">An autonomous personal finance command center that turns messy data into forecast-aware spending intelligence, credit-quality signals, and investment-grade recommendations.</div>
            <div class="chip-row">
                <span class="chip">7-agent intelligence pipeline</span>
                <span class="chip">Schema-flexible ingestion</span>
                <span class="chip">Credit + investment diagnostics</span>
                <span class="chip">Executive-ready report output</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save_uploaded_files(files: list, upload_dir: Path) -> list[str]:
    upload_paths: list[str] = []
    for file in files:
        file_path = upload_dir / file.name
        file_path.write_bytes(file.read())
        upload_paths.append(str(file_path))
    return upload_paths


def _save_uploaded_file(file, upload_dir: Path) -> str | None:
    if file is None:
        return None
    file_path = upload_dir / f"investment_{file.name}"
    file_path.write_bytes(file.read())
    return str(file_path)


def _format_currency(value: float) -> str:
    return f"₹{float(value):,.0f}"


def _render_section_header(title: str, subtitle: str) -> None:
    st.markdown(
        (
            "<div class='panel-header'>"
            f"<p class='panel-title'>{html.escape(title)}</p>"
            f"<p class='panel-sub'>{html.escape(subtitle)}</p>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _render_kpi_grid(items: list[tuple[str, str]]) -> None:
    if not items:
        return

    columns_per_row = 3 if len(items) >= 3 else len(items)
    for start_idx in range(0, len(items), columns_per_row):
        row_items = items[start_idx : start_idx + columns_per_row]
        row_columns = st.columns(columns_per_row)
        for column, (label, value) in zip(row_columns, row_items):
            column.markdown(
                (
                    "<div class='kpi-card'>"
                    f"<div class='kpi-label'>{html.escape(label)}</div>"
                    f"<div class='kpi-value'>{html.escape(value)}</div>"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )


def _render_timeline(status_rows: list[dict[str, str]]) -> None:
    if not status_rows:
        st.info("Pipeline status will appear here when execution starts.")
        return

    chunks = []
    for row in status_rows[-16:]:
        status = str(row.get("status", "running"))
        css = "running"
        if status == "success":
            css = "success"
        elif status in {"failed", "failure"}:
            css = "failed"
        elif status == "retrying":
            css = "retrying"

        agent = html.escape(str(row.get("agent", "Agent")))
        detail = html.escape(str(row.get("detail", "")))
        status_txt = html.escape(status)
        chunks.append(
            (
                f"<div class='timeline-item {css}'>"
                f"<div class='timeline-agent'>{agent} • {status_txt}</div>"
                f"<div class='timeline-detail'>{detail}</div>"
                "</div>"
            )
        )

    st.markdown(f"<div class='timeline'>{''.join(chunks)}</div>", unsafe_allow_html=True)


def _render_action_cards(actions: list[str], cap: int = 4) -> None:
    if not actions:
        st.info("No actions available yet.")
        return

    unique_actions = [item for item in dict.fromkeys([item for item in actions if item])]
    for idx, action in enumerate(unique_actions[:cap], start=1):
        action_text = html.escape(action)
        st.markdown(
            f"<div class='action-card'><span class='action-number'>{idx}</span>{action_text}</div>",
            unsafe_allow_html=True,
        )


def _status_level(value: str) -> str:
    normalized = value.lower().strip()
    if normalized in {"good", "excellent", "low risk", "low"}:
        return "good"
    if normalized in {"moderate", "fair", "medium", "moderate risk"}:
        return "warn"
    return "bad"


def _render_signal_ribbon(signals: list[tuple[str, str, str]]) -> None:
    chips: list[str] = []
    for label, value, level in signals:
        chips.append(
            (
                f"<span class='signal-chip {html.escape(level)}'>"
                f"{html.escape(label)}: {html.escape(value)}"
                "</span>"
            )
        )

    if not chips:
        return

    st.markdown(f"<div class='signal-ribbon'>{''.join(chips)}</div>", unsafe_allow_html=True)


def _render_summary_cards(paragraphs: list[str]) -> None:
    if not paragraphs:
        st.info("No summary paragraphs generated yet.")
        return

    cards: list[str] = []
    for idx, paragraph in enumerate(paragraphs[:4], start=1):
        cards.append(
            (
                "<div class='insight-card'>"
                f"<div class='insight-head'>Signal {idx}</div>"
                f"<div class='insight-text'>{html.escape(str(paragraph))}</div>"
                "</div>"
            )
        )

    st.markdown(f"<div class='insight-grid'>{''.join(cards)}</div>", unsafe_allow_html=True)


def _risk_pill(value: str) -> str:
    level = _status_level(value)
    if level == "good":
        return f"<span class='pill ok'>{html.escape(value)}</span>"
    if level == "warn":
        return f"<span class='pill warn'>{html.escape(value)}</span>"
    return f"<span class='pill bad'>{html.escape(value)}</span>"


def _style_plotly_figure(fig: go.Figure, show_grid: bool = True) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,250,247,0.88)",
        font=dict(color="#5f2a1f", family="Manrope, sans-serif"),
        legend=dict(bgcolor="rgba(255,255,255,0.7)", borderwidth=0),
    )
    if show_grid:
        fig.update_xaxes(gridcolor="rgba(122,31,58,0.15)", zeroline=False)
        fig.update_yaxes(gridcolor="rgba(122,31,58,0.15)", zeroline=False)
    return fig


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

    if not rows:
        return pd.DataFrame({"month": [], "spend": []})

    return pd.DataFrame(rows)


_inject_styles()
_header_block()


with st.sidebar:
    st.header("Input")
    uploaded_files = st.file_uploader(
        "Upload datasets (CSV, JSON, PDF, XLSX, Parquet, TSV)",
        type=["csv", "json", "pdf", "xlsx", "xls", "parquet", "tsv", "txt"],
        accept_multiple_files=True,
    )

    investment_upload = st.file_uploader(
        "Optional investment details file",
        type=["csv", "json", "xlsx", "xls", "parquet", "tsv", "txt"],
        accept_multiple_files=False,
        help=(
            "Provide investment details for better analysis. Useful columns include: "
            "investment type, amount invested, returns/current value, risk level."
        ),
    )

    sample_investment_path = SAMPLE_DIR / "investment_details_sample.csv"
    if sample_investment_path.exists():
        st.download_button(
            label="Download Investment Sample",
            data=sample_investment_path.read_bytes(),
            file_name=sample_investment_path.name,
            mime="text/csv",
            use_container_width=True,
        )

    run_clicked = st.button("Run Full Autopilot", type="primary", use_container_width=True)

    st.caption("Frontend mode: Executive Command Center")

    st.divider()
    st.subheader("Settings")
    retries = st.slider("Retries per agent", min_value=0, max_value=5, value=2)


progress_placeholder = st.empty()
status_placeholder = st.empty()


if run_clicked:
    upload_dir = SAMPLE_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    upload_paths = _save_uploaded_files(uploaded_files or [], upload_dir)
    investment_file_path = _save_uploaded_file(investment_upload, upload_dir)
    st.session_state.last_investment_upload_name = investment_upload.name if investment_upload else None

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
            outputs = run_pipeline(
                input_files=upload_paths,
                investment_file=investment_file_path,
                retries=retries,
                callback=callback,
            )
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
    financial_intelligence = {}
    fi_path = outputs.get("financial_intelligence")
    if fi_path and Path(fi_path).exists():
        financial_intelligence = _load_json(fi_path)

    summary_stats = eda_summary.get("summary_stats", {})
    investment_payload = financial_intelligence.get("investment_analysis", {}) if isinstance(financial_intelligence, dict) else {}
    credit_block = financial_intelligence.get("credit_score", {}) if isinstance(financial_intelligence, dict) else {}

    kpi_items = [
        ("Total Income", _format_currency(summary_stats.get("total_income", 0))),
        ("Total Expense", _format_currency(summary_stats.get("total_expense", 0))),
        ("Savings Rate", f"{risk_score.get('savings_rate', 0) * 100:.1f}%"),
        ("Risk Score", f"{risk_score.get('score', 0)} • {risk_score.get('label', 'N/A')}"),
        (
            "Credit Score",
            f"{credit_block.get('score', 'N/A')} • {credit_block.get('category', 'N/A')}",
        ),
        ("Investment Quality", str(investment_payload.get("status", "N/A"))),
    ]
    _render_kpi_grid(kpi_items)

    warning_count = len(forecast.get("warnings", []))
    warning_level = "good" if warning_count == 0 else ("warn" if warning_count < 4 else "bad")
    _render_signal_ribbon(
        [
            ("Risk", str(risk_score.get("label", "Unknown")), _status_level(str(risk_score.get("label", "Unknown")))),
            ("Credit", str(credit_block.get("category", "Unknown")), _status_level(str(credit_block.get("category", "Unknown")))),
            ("Investment", str(investment_payload.get("status", "Unknown")), _status_level(str(investment_payload.get("status", "Unknown")))),
            ("Forecast Warnings", str(warning_count), warning_level),
        ]
    )

    tab_overview, tab_spending, tab_intelligence, tab_data = st.tabs(
        ["Command Center", "Spending Atlas", "Intelligence Lab", "Data Vault"]
    )

    with tab_overview:
        col_left, col_right = st.columns([1.0, 1.35])

        with col_left:
            _render_section_header("Risk Posture", "Risk and credit position in one glance.")
            gauge_fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=float(risk_score.get("score", 0)),
                    title={"text": f"{risk_score.get('label', 'Risk')}"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#e76f51", "thickness": 0.25},
                        "steps": [
                            {"range": [0, 30], "color": "#c7f0d8"},
                            {"range": [30, 60], "color": "#ffd58f"},
                            {"range": [60, 100], "color": "#ffb5ab"},
                        ],
                    },
                )
            )
            gauge_fig.update_layout(
                margin=dict(l=10, r=10, t=35, b=0),
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#5f2a1f", size=16),
            )
            st.plotly_chart(gauge_fig, use_container_width=True)

            if credit_block:
                _render_section_header(
                    "Credit Strength",
                    "Estimated credit range based on payment consistency and leverage.",
                )
                credit_fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=float(credit_block.get("score", 300)),
                        title={"text": f"{credit_block.get('category', 'Credit')}"},
                        gauge={
                            "axis": {"range": [300, 850]},
                            "bar": {"color": "#f4a261", "thickness": 0.25},
                            "steps": [
                                {"range": [300, 550], "color": "#ffb5ab"},
                                {"range": [550, 650], "color": "#ffd79d"},
                                {"range": [650, 750], "color": "#c7f0d8"},
                                {"range": [750, 850], "color": "#afe8c8"},
                            ],
                        },
                    )
                )
                credit_fig.update_layout(
                    margin=dict(l=10, r=10, t=35, b=0),
                    height=320,
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#5f2a1f", size=16),
                )
                st.plotly_chart(credit_fig, use_container_width=True)

            if st.session_state.agent_status:
                _render_section_header("Execution Timeline", "Latest agent states from the active run.")
                _render_timeline(st.session_state.agent_status)

        with col_right:
            _render_section_header(
                "Executive Briefing",
                "Narrative interpretation of behavior, risk, and forecast context.",
            )
            _render_summary_cards(insights.get("summary_paragraphs", []))
            st.divider()

            st.markdown("<p class='panel-title' style='margin-top:10px;'>Priority Actions</p>", unsafe_allow_html=True)
            top_actions: list[str] = []
            top_actions.extend([rec.get("recommendation", "") for rec in insights.get("recommendations", [])])
            top_actions.extend(financial_intelligence.get("recommendations", []) if financial_intelligence else [])
            _render_action_cards(top_actions, cap=5)

            invest_status = str(investment_payload.get("status", "N/A"))
            invest_pill = _risk_pill(invest_status)
            risk_pill = _risk_pill(str(risk_score.get("label", "Unknown")))

            st.markdown(
                (
                    "<div style='margin-top:10px;'>"
                    f"{risk_pill}"
                    f"{invest_pill}"
                    f"<span class='pill warn'>Forecast Warnings: {warning_count}</span>"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )

    with tab_spending:
        category_table = (
            clean_df.assign(expense=clean_df["amount"].where(clean_df["amount"] < 0, 0).abs())
            .groupby("category", as_index=False)["expense"]
            .sum()
            .rename(columns={"expense": "total_spend"})
            .sort_values("total_spend", ascending=False)
        )
        trend_df = _monthly_spend_from_eda(eda_summary)

        left_col, right_col = st.columns([1.15, 1.0])
        with left_col:
            _render_section_header(
                "Category Spend Landscape",
                "Distribution and concentration of spend by category.",
            )
            donut_fig = px.pie(
                category_table,
                values="total_spend",
                names="category",
                hole=0.58,
                color_discrete_sequence=["#e76f51", "#f4a261", "#e9c46a", "#d1495b", "#7a1f3a", "#ff7f51", "#a44a3f"],
            )
            donut_fig.update_traces(textposition="inside", textinfo="percent+label")
            donut_fig = _style_plotly_figure(donut_fig, show_grid=False)
            donut_fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(donut_fig, use_container_width=True)

        with right_col:
            _render_section_header("Monthly Spend Trajectory", "Trend of total expenses over time.")
            area_fig = px.area(
                trend_df,
                x="month",
                y="spend",
                line_shape="spline",
                color_discrete_sequence=["#e76f51"],
            )
            area_fig.update_traces(line_width=3)
            area_fig = _style_plotly_figure(area_fig)
            area_fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(area_fig, use_container_width=True)

        _render_section_header(
            "Spend Table And Forecast Overlay",
            "Current versus projected next-month spending by category.",
        )
        st.dataframe(category_table, use_container_width=True)

        trend_fig = px.line(
            trend_df,
            x="month",
            y="spend",
            markers=True,
            color_discrete_sequence=["#e76f51"],
        )
        trend_fig = _style_plotly_figure(trend_fig)
        trend_fig.update_layout(margin=dict(l=10, r=10, t=10, b=0))
        st.plotly_chart(trend_fig, use_container_width=True)

        if st.toggle("Show month-over-month comparison"):
            mom_df = trend_df.copy()
            mom_df["pct_change"] = mom_df["spend"].pct_change().fillna(0) * 100
            st.dataframe(mom_df, use_container_width=True)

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
            color_discrete_sequence=["#e76f51", "#7a1f3a"],
        )
        forecast_fig = _style_plotly_figure(forecast_fig)
        forecast_fig.update_layout(margin=dict(l=10, r=10, t=10, b=0))
        st.plotly_chart(forecast_fig, use_container_width=True)

        if warning_categories:
            st.warning("Overspend warning categories: " + ", ".join(sorted(warning_categories)))

    with tab_intelligence:
        c1, c2 = st.columns([1.0, 1.2])
        with c1:
            _render_section_header(
                "Credit Score Analysis",
                "Determinants of estimated creditworthiness.",
            )
            st.write(f"Score: {credit_block.get('score', 'N/A')}")
            st.write(f"Category: {credit_block.get('category', 'N/A')}")
            reason_list = credit_block.get("reasons", [])
            if not reason_list:
                st.info("No credit factors available for this run.")
            for reason in reason_list:
                st.write(f"- {reason}")

            st.markdown(
                "<p class='block-note'>Investment file used: " + html.escape(str(st.session_state.last_investment_upload_name or "Not provided")) + "</p>",
                unsafe_allow_html=True,
            )

        with c2:
            _render_section_header(
                "Investment Quality Analysis",
                "Portfolio quality relative to returns, diversification, and risk fit.",
            )
            st.write(f"Status: {investment_payload.get('status', 'N/A')}")
            st.write(investment_payload.get("summary", "No summary available."))
            issue_list = investment_payload.get("issues", [])
            if not issue_list:
                st.info("No portfolio issues detected in this run.")
            for issue in issue_list:
                st.write(f"- {issue}")

            st.markdown("<p class='panel-title' style='margin-top:12px;'>Smart Recommendations</p>", unsafe_allow_html=True)
            _render_action_cards(financial_intelligence.get("recommendations", []) if financial_intelligence else [], cap=5)

    with tab_data:
        _render_section_header("Agent Progress Log", "Execution states and retry behavior from current run.")
        _render_timeline(st.session_state.agent_status)

        st.markdown("<p class='panel-title' style='margin-top:14px;'>Raw Transactions</p>", unsafe_allow_html=True)
        st.dataframe(transactions_df.head(300), use_container_width=True)

        st.markdown("<p class='panel-title' style='margin-top:14px;'>Generated Charts</p>", unsafe_allow_html=True)
        chart_columns = st.columns(3)
        for idx, chart_name in enumerate(["spending_bar.png", "trend_line.png", "correlation_heatmap.png"]):
            chart_path = OUTPUT_DIR / "charts" / chart_name
            if chart_path.exists():
                chart_columns[idx % 3].image(str(chart_path), caption=chart_name)

        controls = st.columns(2)
        report_path = Path(outputs["report"])
        if report_path.exists():
            controls[0].download_button(
                label="Download PDF Report",
                data=report_path.read_bytes(),
                file_name=report_path.name,
                mime="application/pdf",
            )

        fi_download_path = outputs.get("financial_intelligence")
        if fi_download_path and Path(fi_download_path).exists():
            controls[1].download_button(
                label="Download Financial Intelligence JSON",
                data=Path(fi_download_path).read_bytes(),
                file_name=Path(fi_download_path).name,
                mime="application/json",
            )
else:
    st.markdown(
        """
        <div class="empty-shell">
            <h3 class="panel-title" style="margin-bottom:6px;">Ready For Launch</h3>
            <p class="panel-sub">Upload any transaction dataset and optionally an investment file to start the 7-agent autopilot run.</p>
            <div class="empty-grid">
                <div class="empty-card">
                    <p class="panel-title">1. Ingest Anything</p>
                    <p class="block-note">CSV, JSON, PDF, XLSX, Parquet, TSV with flexible schemas.</p>
                </div>
                <div class="empty-card">
                    <p class="panel-title">2. Intelligence Pipeline</p>
                    <p class="block-note">Automatic cleaning, EDA, risk, forecast, insights, and credit-investment diagnostics.</p>
                </div>
                <div class="empty-card">
                    <p class="panel-title">3. Actionable Outputs</p>
                    <p class="block-note">Interactive dashboard, downloadable report, and structured intelligence JSON.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
