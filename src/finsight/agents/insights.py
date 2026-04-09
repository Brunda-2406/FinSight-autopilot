from __future__ import annotations

import importlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from finsight.config import CHART_DIR, EDA_SUMMARY_FILE, FORECAST_FILE, INSIGHTS_FILE, REPORT_FILE, RISK_SCORE_FILE, ensure_output_dirs
from finsight.utils.io_utils import read_json, write_json

try:
    groq_module = importlib.import_module("groq")
    Groq = getattr(groq_module, "Groq", None)
except Exception:  # pragma: no cover - optional dependency
    Groq = None

try:
    anthropic_module = importlib.import_module("anthropic")
    Anthropic = getattr(anthropic_module, "Anthropic", None)
except Exception:  # pragma: no cover - optional dependency
    Anthropic = None


load_dotenv()


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _safe_parse_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_BLOCK.search(text)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


def _build_prompts(eda_summary: dict[str, Any], risk_score: dict[str, Any], forecast: dict[str, Any]) -> tuple[str, str]:
    system_prompt = (
        "You are a personal finance advisor. Analyze the following financial data and provide "
        "a concise health report."
    )
    user_prompt = (
        "Here is the data:\n"
        f"EDA: {json.dumps(eda_summary)}\n"
        f"Risk: {json.dumps(risk_score)}\n"
        f"Forecast: {json.dumps(forecast)}\n\n"
        "Return JSON with this exact schema:\n"
        "{\n"
        '  "summary_paragraphs": ["paragraph1", "paragraph2", "paragraph3"],\n'
        '  "recommendations": [\n'
        '    {"recommendation": "...", "estimated_savings": number},\n'
        '    {"recommendation": "...", "estimated_savings": number},\n'
        '    {"recommendation": "...", "estimated_savings": number}\n'
        "  ]\n"
        "}\n"
    )
    return system_prompt, user_prompt


def _call_groq(
    eda_summary: dict[str, Any],
    risk_score: dict[str, Any],
    forecast: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or Groq is None:
        return None, None

    model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant"
    system_prompt, user_prompt = _build_prompts(eda_summary, risk_score, forecast)

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            max_tokens=900,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        text_output = response.choices[0].message.content or ""
        parsed = _safe_parse_json(text_output)
        return parsed, model
    except Exception:
        return None, None


def _call_claude(
    eda_summary: dict[str, Any],
    risk_score: dict[str, Any],
    forecast: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key or Anthropic is None:
        return None, None

    system_prompt, user_prompt = _build_prompts(eda_summary, risk_score, forecast)

    try:
        client = Anthropic(api_key=api_key)
        model = "claude-sonnet-4-20250514"
        response = client.messages.create(
            model=model,
            max_tokens=900,
            temperature=0.2,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )

        text_output = "\n".join(block.text for block in response.content if hasattr(block, "text"))
        parsed = _safe_parse_json(text_output)
        return parsed, model
    except Exception:
        return None, None


def _fallback_insights(eda_summary: dict[str, Any], risk_score: dict[str, Any], forecast: dict[str, Any]) -> dict[str, Any]:
    top_categories = eda_summary.get("top_categories", [])
    top_text = ", ".join(item.get("category", "Other") for item in top_categories[:3]) or "mixed categories"
    total_predicted = float(forecast.get("total_predicted", 0.0))
    warnings = forecast.get("warnings", [])

    first_warning = warnings[0]["category"] if warnings else "high variance categories"

    summary = [
        (
            f"Your financial risk score is {risk_score.get('score', 0)} ({risk_score.get('label', 'Unknown')}). "
            f"Debt-to-income ratio is {risk_score.get('debt_ratio', 0):.2f}, and savings rate is "
            f"{risk_score.get('savings_rate', 0):.2f}."
        ),
        (
            f"EDA indicates that the largest spending concentration is in {top_text}. "
            "This suggests a clear opportunity to control recurring discretionary outflow."
        ),
        (
            f"Forecasted next-month spend is {total_predicted:.2f}. "
            f"The biggest near-term overspend risk appears in {first_warning}."
        ),
    ]

    rec_base = max(total_predicted * 0.05, 100.0)
    recommendations = [
        {
            "recommendation": "Cap discretionary food and shopping spends with a weekly limit.",
            "estimated_savings": round(rec_base, 2),
        },
        {
            "recommendation": "Review subscriptions and remove low-usage plans.",
            "estimated_savings": round(rec_base * 0.6, 2),
        },
        {
            "recommendation": "Auto-transfer savings on salary credit date before variable spending.",
            "estimated_savings": round(rec_base * 0.8, 2),
        },
    ]

    return {
        "summary_paragraphs": summary,
        "recommendations": recommendations,
        "model": "fallback-rule-engine",
    }


def _build_report(
    report_path: Path,
    eda_summary: dict[str, Any],
    risk_score: dict[str, Any],
    forecast: dict[str, Any],
    insights_payload: dict[str, Any],
) -> None:
    doc = SimpleDocTemplate(str(report_path), pagesize=A4)
    styles = getSampleStyleSheet()

    story = [
        Paragraph("FinSight Autopilot Financial Health Report", styles["Title"]),
        Spacer(1, 10),
        Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]),
        Spacer(1, 14),
        Paragraph("Risk Score", styles["Heading2"]),
        Paragraph(
            (
                f"Score: {risk_score.get('score', 0)} ({risk_score.get('label', 'Unknown')}) | "
                f"Debt ratio: {risk_score.get('debt_ratio', 0)} | "
                f"Savings rate: {risk_score.get('savings_rate', 0)}"
            ),
            styles["Normal"],
        ),
        Spacer(1, 12),
    ]

    story.append(Paragraph("Forecast Table", styles["Heading2"]))
    table_data = [["Category", "Predicted Next Month Spend"]]
    for category, amount in forecast.get("next_month", {}).items():
        table_data.append([str(category), f"{float(amount):.2f}"])

    forecast_table = Table(table_data, hAlign="LEFT")
    forecast_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B3D91")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([forecast_table, Spacer(1, 12)])

    story.append(Paragraph("Narrative Insights", styles["Heading2"]))
    for paragraph in insights_payload.get("summary_paragraphs", []):
        story.extend([Paragraph(str(paragraph), styles["BodyText"]), Spacer(1, 8)])

    story.append(Paragraph("Top 3 Recommendations", styles["Heading2"]))
    for rec in insights_payload.get("recommendations", []):
        text = f"- {rec.get('recommendation', '')} (Estimated savings: {rec.get('estimated_savings', 0)})"
        story.extend([Paragraph(text, styles["BodyText"]), Spacer(1, 6)])

    story.append(Spacer(1, 10))
    story.append(Paragraph("Charts", styles["Heading2"]))
    for filename in ["spending_bar.png", "trend_line.png", "correlation_heatmap.png"]:
        chart_path = CHART_DIR / filename
        if chart_path.exists():
            story.extend(
                [
                    Spacer(1, 8),
                    Paragraph(filename.replace("_", " ").replace(".png", "").title(), styles["Heading3"]),
                    Image(str(chart_path), width=480, height=260),
                ]
            )

    doc.build(story)


def run(
    eda_summary_path: Path = EDA_SUMMARY_FILE,
    risk_score_path: Path = RISK_SCORE_FILE,
    forecast_path: Path = FORECAST_FILE,
    insights_output_path: Path = INSIGHTS_FILE,
    report_output_path: Path = REPORT_FILE,
) -> dict[str, str]:
    ensure_output_dirs()
    eda_summary = read_json(eda_summary_path)
    risk_score = read_json(risk_score_path)
    forecast = read_json(forecast_path)

    llm_payload, llm_model = _call_groq(eda_summary, risk_score, forecast)
    if llm_payload is None:
        llm_payload, llm_model = _call_claude(eda_summary, risk_score, forecast)

    if llm_payload and "summary_paragraphs" in llm_payload and "recommendations" in llm_payload:
        insights_payload = {
            "summary_paragraphs": llm_payload["summary_paragraphs"][:3],
            "recommendations": llm_payload["recommendations"][:3],
            "model": llm_model or "llm",
        }
    else:
        insights_payload = _fallback_insights(eda_summary, risk_score, forecast)

    write_json(insights_output_path, insights_payload)
    _build_report(report_output_path, eda_summary, risk_score, forecast, insights_payload)

    return {
        "insights": str(insights_output_path),
        "report": str(report_output_path),
    }
