from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from finsight.config import CHART_DIR, CLEAN_DATA_FILE, EDA_SUMMARY_FILE, ensure_output_dirs
from finsight.utils.io_utils import pivot_to_nested_dict, write_json


def _expense_amount(row: pd.Series) -> float:
    amount = float(row["amount"])
    category = str(row.get("category", "Other"))
    if category == "Income":
        return 0.0
    if amount < 0:
        return abs(amount)
    return amount


def run(input_path: Path = CLEAN_DATA_FILE, output_path: Path = EDA_SUMMARY_FILE) -> Path:
    ensure_output_dirs()
    df = pd.read_parquet(input_path)

    if df.empty:
        raise ValueError("Cleaned data is empty. Cannot run EDA agent.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)

    df["spend_amount"] = df.apply(_expense_amount, axis=1)

    monthly_category = (
        df.pivot_table(
            index="month",
            columns="category",
            values="spend_amount",
            aggfunc="sum",
            fill_value=0.0,
        )
        .sort_index()
    )

    rolling_avg = monthly_category.rolling(window=3, min_periods=1).mean()

    spikes: list[dict[str, float | str]] = []
    for month in monthly_category.index:
        for category in monthly_category.columns:
            amount = float(monthly_category.at[month, category])
            avg = float(rolling_avg.at[month, category])
            if avg > 0 and amount > 1.5 * avg:
                spikes.append(
                    {
                        "category": str(category),
                        "month": str(month),
                        "amount": round(amount, 2),
                        "avg": round(avg, 2),
                    }
                )

    df["income_component"] = df["amount"].clip(lower=0)
    df["expense_component"] = df["amount"].where(df["amount"] < 0, 0).abs()

    monthly_income = df.groupby("month")["income_component"].sum().sort_index()
    monthly_expense = df.groupby("month")["expense_component"].sum().sort_index()
    net_savings = (monthly_income - monthly_expense).round(2)

    category_totals = monthly_category.sum().sort_values(ascending=False)
    if "Income" in category_totals.index:
        category_totals = category_totals.drop(index="Income")

    top_categories = [
        {"category": str(category), "total": round(float(total), 2)}
        for category, total in category_totals.head(3).items()
    ]

    CHART_DIR.mkdir(parents=True, exist_ok=True)

    bar_path = CHART_DIR / "spending_bar.png"
    plt.figure(figsize=(10, 5))
    category_totals.head(10).plot(kind="bar", color="#1f77b4")
    plt.title("Total Spending by Category")
    plt.ylabel("Amount")
    plt.tight_layout()
    plt.savefig(bar_path)
    plt.close()

    trend_path = CHART_DIR / "trend_line.png"
    trend_df = pd.DataFrame(
        {
            "income": monthly_income,
            "expense": monthly_expense,
            "net_savings": net_savings,
        }
    )
    plt.figure(figsize=(10, 5))
    trend_df.plot(marker="o")
    plt.title("Monthly Income vs Expense vs Savings")
    plt.ylabel("Amount")
    plt.tight_layout()
    plt.savefig(trend_path)
    plt.close()

    heatmap_path = CHART_DIR / "correlation_heatmap.png"
    corr = monthly_category.corr(numeric_only=True)
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu", cbar=True)
    plt.title("Category Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(heatmap_path)
    plt.close()

    payload = {
        "monthly_totals": pivot_to_nested_dict(monthly_category),
        "spikes": spikes,
        "top_categories": top_categories,
        "net_savings_per_month": {month: round(float(value), 2) for month, value in net_savings.items()},
        "summary_stats": {
            "total_income": round(float(df["income_component"].sum()), 2),
            "total_expense": round(float(df["expense_component"].sum()), 2),
            "net_savings": round(float(df["income_component"].sum() - df["expense_component"].sum()), 2),
        },
        "rolling_3m_avg": pivot_to_nested_dict(rolling_avg),
        "chart_paths": {
            "bar": str(bar_path),
            "trend": str(trend_path),
            "heatmap": str(heatmap_path),
        },
    }

    write_json(output_path, payload)
    return output_path
