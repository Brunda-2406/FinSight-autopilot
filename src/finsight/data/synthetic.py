from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd
from faker import Faker

from finsight.config import SAMPLE_DIR, ensure_output_dirs


_FAKE = Faker("en_IN")

_EXPENSE_WEIGHTS = {
    "Food": 0.20,
    "Rent": 0.08,
    "EMI": 0.08,
    "Subscriptions": 0.08,
    "Transport": 0.12,
    "Shopping": 0.14,
    "Healthcare": 0.10,
    "Utilities": 0.10,
    "Other": 0.10,
}

_EXPENSE_DESCRIPTIONS = {
    "Food": ["Swiggy order", "Zomato payment", "Grocery purchase", "Restaurant bill"],
    "Rent": ["Monthly house rent", "Apartment lease transfer"],
    "EMI": ["HDFC EMI payment", "Loan repayment"],
    "Subscriptions": ["Netflix monthly", "Spotify subscription", "Prime renewal"],
    "Transport": ["Uber ride", "Fuel refill", "Metro pass"],
    "Shopping": ["Amazon shopping", "Flipkart order", "Retail store purchase"],
    "Healthcare": ["Pharmacy bill", "Clinic consultation", "Health test"],
    "Utilities": ["Electricity bill", "Water bill", "Internet recharge"],
    "Other": ["Misc expense", "Service charge", "ATM fee"],
}

_SCENARIOS: dict[str, dict[str, Any]] = {
    "balanced_household": {
        "income_range": (65000, 120000),
        "bonus_chance": 0.28,
        "weights": {
            "Food": 0.18,
            "Rent": 0.12,
            "EMI": 0.08,
            "Subscriptions": 0.08,
            "Transport": 0.12,
            "Shopping": 0.14,
            "Healthcare": 0.10,
            "Utilities": 0.10,
            "Other": 0.08,
        },
    },
    "debt_stressed": {
        "income_range": (45000, 80000),
        "bonus_chance": 0.10,
        "weights": {
            "Food": 0.12,
            "Rent": 0.12,
            "EMI": 0.28,
            "Subscriptions": 0.04,
            "Transport": 0.10,
            "Shopping": 0.10,
            "Healthcare": 0.10,
            "Utilities": 0.10,
            "Other": 0.04,
        },
    },
    "subscription_heavy": {
        "income_range": (55000, 95000),
        "bonus_chance": 0.22,
        "weights": {
            "Food": 0.10,
            "Rent": 0.10,
            "EMI": 0.06,
            "Subscriptions": 0.26,
            "Transport": 0.10,
            "Shopping": 0.12,
            "Healthcare": 0.08,
            "Utilities": 0.12,
            "Other": 0.06,
        },
    },
    "high_income_growth": {
        "income_range": (90000, 180000),
        "bonus_chance": 0.45,
        "weights": {
            "Food": 0.14,
            "Rent": 0.10,
            "EMI": 0.06,
            "Subscriptions": 0.10,
            "Transport": 0.12,
            "Shopping": 0.20,
            "Healthcare": 0.08,
            "Utilities": 0.10,
            "Other": 0.10,
        },
    },
}


def _sample_expense_category(weights: dict[str, float] | None = None) -> str:
    weights = weights or _EXPENSE_WEIGHTS
    categories = list(weights.keys())
    weights_values = list(weights.values())
    return random.choices(categories, weights=weights_values, k=1)[0]


def _sample_amount_for_category(category: str) -> float:
    ranges = {
        "Food": (100, 1500),
        "Rent": (8000, 25000),
        "EMI": (3000, 15000),
        "Subscriptions": (149, 1999),
        "Transport": (80, 2200),
        "Shopping": (300, 4500),
        "Healthcare": (200, 3500),
        "Utilities": (250, 5000),
        "Other": (100, 2500),
    }
    lower, upper = ranges[category]
    return round(random.uniform(lower, upper), 2)


def _scenario_rows(total_rows: int, months: int, scenario: dict[str, Any]) -> pd.DataFrame:
    month_starts = pd.date_range(end=pd.Timestamp.today().replace(day=1), periods=months, freq="MS")
    rows: list[dict[str, object]] = []

    expense_rows_per_month = max((total_rows // months) - 2, 1)
    income_min, income_max = scenario["income_range"]
    bonus_chance = float(scenario["bonus_chance"])
    weights = scenario["weights"]

    for month_start in month_starts:
        income_amount = round(random.uniform(income_min, income_max), 2)
        income_date = month_start + pd.Timedelta(days=random.randint(0, 2))
        rows.append(
            {
                "date": income_date.strftime("%Y-%m-%d"),
                "description": random.choice(["Salary credited", "Monthly salary", "Income transfer"]),
                "amount": income_amount,
                "currency": "INR",
            }
        )

        if random.random() < bonus_chance:
            bonus_amount = round(random.uniform(income_min * 0.08, income_max * 0.22), 2)
            rows.append(
                {
                    "date": (month_start + pd.Timedelta(days=random.randint(3, 8))).strftime("%Y-%m-%d"),
                    "description": random.choice(["Performance bonus", "Incentive payout"]),
                    "amount": bonus_amount,
                    "currency": "INR",
                }
            )

        for _ in range(expense_rows_per_month):
            category = _sample_expense_category(weights)
            description = random.choice(_EXPENSE_DESCRIPTIONS[category])
            amount = -_sample_amount_for_category(category)
            txn_date = month_start + pd.Timedelta(days=random.randint(0, 27))
            if txn_date.month != month_start.month:
                txn_date = month_start + pd.Timedelta(days=27)

            rows.append(
                {
                    "date": txn_date.strftime("%Y-%m-%d"),
                    "description": f"{description} {_FAKE.word()}",
                    "amount": amount,
                    "currency": "INR",
                }
            )

    df = pd.DataFrame(rows)
    if len(df) < 500:
        multiplier = (500 // max(len(df), 1)) + 1
        df = pd.concat([df] * multiplier, ignore_index=True).head(500)

    return df.sort_values("date").reset_index(drop=True)


def _to_schema_canonical(df: pd.DataFrame) -> pd.DataFrame:
    return df[["date", "description", "amount", "currency"]].copy()


def _to_schema_ledger(df: pd.DataFrame) -> pd.DataFrame:
    ledger = pd.DataFrame()
    ledger["posted_on"] = pd.to_datetime(df["date"]).dt.strftime("%d-%m-%Y")
    ledger["merchant_note"] = df["description"]
    ledger["debit_inr"] = df["amount"].where(df["amount"] < 0, 0.0).abs().round(2)
    ledger["credit_inr"] = df["amount"].where(df["amount"] > 0, 0.0).round(2)
    ledger["currency_code"] = df["currency"]
    return ledger


def _to_schema_consumer_json(df: pd.DataFrame) -> list[dict[str, object]]:
    records = []
    for row in df.to_dict(orient="records"):
        amount = float(row["amount"])
        records.append(
            {
                "event_time": str(row["date"]),
                "item_title": str(row["description"]),
                "settlement_value": f"{abs(amount):.2f}",
                "settlement_currency": row["currency"],
                "flow_type": "credit" if amount > 0 else "debit",
            }
        )
    return records


def _to_schema_corp_ops(df: pd.DataFrame) -> pd.DataFrame:
    corp = pd.DataFrame()
    corp["txn_timestamp"] = pd.to_datetime(df["date"]).dt.strftime("%Y/%m/%d")
    corp["counterparty"] = df["description"].str.replace(" ", "_", regex=False)
    corp["value_rupees"] = df["amount"].map(lambda value: f"Rs {value:,.2f}")
    corp["ops_team"] = [_FAKE.random_element(elements=("alpha", "beta", "gamma")) for _ in range(len(df))]
    return corp


def generate_synthetic_transactions(
    total_rows: int = 600,
    months: int = 6,
    output_path: Path | None = None,
) -> Path:
    ensure_output_dirs()
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    if output_path is None:
        output_path = SAMPLE_DIR / "synthetic_transactions.csv"

    default_scenario = {
        "income_range": (45000, 120000),
        "bonus_chance": 0.35,
        "weights": _EXPENSE_WEIGHTS,
    }
    df = _scenario_rows(total_rows=total_rows, months=months, scenario=default_scenario)
    df.to_csv(output_path, index=False)
    return output_path


def generate_diverse_datasets(
    total_rows: int = 650,
    months: int = 8,
    output_dir: Path | None = None,
) -> Path:
    ensure_output_dirs()
    root_dir = output_dir or (SAMPLE_DIR / "diverse_datasets")
    root_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, str]] = []

    for scenario_name, scenario in _SCENARIOS.items():
        scenario_df = _scenario_rows(total_rows=total_rows, months=months, scenario=scenario)

        canonical_path = root_dir / f"{scenario_name}_canonical.csv"
        _to_schema_canonical(scenario_df).to_csv(canonical_path, index=False)
        manifest.append(
            {
                "dataset": canonical_path.name,
                "scenario": scenario_name,
                "schema": "canonical",
                "path": str(canonical_path),
            }
        )

        ledger_path = root_dir / f"{scenario_name}_ledger.csv"
        _to_schema_ledger(scenario_df).to_csv(ledger_path, index=False)
        manifest.append(
            {
                "dataset": ledger_path.name,
                "scenario": scenario_name,
                "schema": "ledger",
                "path": str(ledger_path),
            }
        )

        consumer_path = root_dir / f"{scenario_name}_consumer.json"
        consumer_payload = {"records": _to_schema_consumer_json(scenario_df)}
        consumer_path.write_text(json.dumps(consumer_payload, indent=2), encoding="utf-8")
        manifest.append(
            {
                "dataset": consumer_path.name,
                "scenario": scenario_name,
                "schema": "consumer_json",
                "path": str(consumer_path),
            }
        )

        corp_path = root_dir / f"{scenario_name}_corp_ops.xlsx"
        _to_schema_corp_ops(scenario_df).to_excel(corp_path, index=False)
        manifest.append(
            {
                "dataset": corp_path.name,
                "scenario": scenario_name,
                "schema": "corporate_ops",
                "path": str(corp_path),
            }
        )

    manifest_path = root_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


if __name__ == "__main__":
    path = generate_diverse_datasets()
    print(path)
