from __future__ import annotations

from pathlib import Path

import pandas as pd

from finsight.config import CLEAN_DATA_FILE, EDA_SUMMARY_FILE, RISK_SCORE_FILE, ensure_output_dirs
from finsight.utils.io_utils import read_json, write_json


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def _label_from_score(score: int) -> str:
    if score <= 30:
        return "Low Risk"
    if score <= 60:
        return "Moderate Risk"
    return "High Risk"


def _overspend_count(monthly_totals: dict[str, dict[str, float]]) -> int:
    count = 0
    for category, month_map in monthly_totals.items():
        if category == "Income":
            continue
        ordered_months = sorted(month_map.keys())
        if len(ordered_months) < 2:
            continue

        values = [float(month_map[month]) for month in ordered_months]
        current = values[-1]
        history = values[-4:-1] if len(values) > 3 else values[:-1]
        if not history:
            continue

        avg = sum(history) / len(history)
        if avg > 0 and current > 1.3 * avg:
            count += 1
    return count


def run(
    clean_data_path: Path = CLEAN_DATA_FILE,
    eda_summary_path: Path = EDA_SUMMARY_FILE,
    output_path: Path = RISK_SCORE_FILE,
) -> Path:
    ensure_output_dirs()
    clean_df = pd.read_parquet(clean_data_path)
    eda_summary = read_json(eda_summary_path)

    if clean_df.empty:
        raise ValueError("Cleaned data is empty. Cannot compute risk score.")

    clean_df["date"] = pd.to_datetime(clean_df["date"], errors="coerce")
    clean_df = clean_df.dropna(subset=["date"])
    clean_df["month"] = clean_df["date"].dt.to_period("M").astype(str)

    incomes = clean_df["amount"].where(clean_df["amount"] > 0, 0.0)
    expenses = clean_df["amount"].where(clean_df["amount"] < 0, 0.0).abs()

    total_income = float(incomes.sum())
    total_expense = float(expenses.sum())
    net_savings = total_income - total_expense

    debt_mask = (clean_df["category"] == "EMI") | clean_df["description"].str.contains("loan", case=False, na=False)
    debt_payment = float(clean_df.loc[debt_mask, "amount"].abs().sum())

    debt_ratio = debt_payment / total_income if total_income > 0 else 1.0
    savings_rate = net_savings / total_income if total_income > 0 else 0.0

    monthly_spend = clean_df.groupby("month")["amount"].apply(lambda s: s[s < 0].abs().sum()).sort_index()
    volatility = float(monthly_spend.std(ddof=0)) if not monthly_spend.empty else 0.0
    avg_monthly_spend = float(monthly_spend.mean()) if not monthly_spend.empty else 0.0
    volatility_ratio = volatility / avg_monthly_spend if avg_monthly_spend > 0 else 0.0

    monthly_totals = eda_summary.get("monthly_totals", {})
    overspend_count = _overspend_count(monthly_totals)
    tracked_categories = max(len([name for name in monthly_totals.keys() if name != "Income"]), 1)

    debt_sub = _clamp(debt_ratio)
    savings_sub = _clamp(1 - savings_rate)
    volatility_sub = _clamp(volatility_ratio)
    overspend_sub = _clamp(overspend_count / tracked_categories)

    weighted_score = (
        debt_sub * 30
        + savings_sub * 25
        + volatility_sub * 25
        + overspend_sub * 20
    )

    score = int(round(_clamp(weighted_score / 100.0, 0.0, 1.0) * 100))
    label = _label_from_score(score)

    payload = {
        "score": score,
        "label": label,
        "debt_ratio": round(float(debt_ratio), 4),
        "savings_rate": round(float(savings_rate), 4),
        "volatility": round(float(volatility), 4),
        "overspend_count": int(overspend_count),
        "subscores": {
            "debt_to_income": round(float(debt_sub), 4),
            "savings": round(float(savings_sub), 4),
            "volatility": round(float(volatility_sub), 4),
            "overspend": round(float(overspend_sub), 4),
        },
    }

    write_json(output_path, payload)
    return output_path
