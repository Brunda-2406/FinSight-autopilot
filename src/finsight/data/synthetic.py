from __future__ import annotations

import random
from pathlib import Path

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


def _sample_expense_category() -> str:
    categories = list(_EXPENSE_WEIGHTS.keys())
    weights = list(_EXPENSE_WEIGHTS.values())
    return random.choices(categories, weights=weights, k=1)[0]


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


def generate_synthetic_transactions(
    total_rows: int = 600,
    months: int = 6,
    output_path: Path | None = None,
) -> Path:
    ensure_output_dirs()
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    if output_path is None:
        output_path = SAMPLE_DIR / "synthetic_transactions.csv"

    month_starts = pd.date_range(end=pd.Timestamp.today().replace(day=1), periods=months, freq="MS")
    rows: list[dict[str, object]] = []

    expense_rows_per_month = max((total_rows // months) - 2, 1)

    for month_start in month_starts:
        income_amount = round(random.uniform(45000, 120000), 2)
        income_date = month_start + pd.Timedelta(days=random.randint(0, 2))
        rows.append(
            {
                "date": income_date.strftime("%Y-%m-%d"),
                "description": random.choice(["Salary credited", "Monthly salary", "Income transfer"]),
                "amount": income_amount,
                "currency": "INR",
            }
        )

        if random.random() < 0.35:
            bonus_amount = round(random.uniform(5000, 25000), 2)
            rows.append(
                {
                    "date": (month_start + pd.Timedelta(days=random.randint(3, 8))).strftime("%Y-%m-%d"),
                    "description": random.choice(["Performance bonus", "Incentive payout"]),
                    "amount": bonus_amount,
                    "currency": "INR",
                }
            )

        for _ in range(expense_rows_per_month):
            category = _sample_expense_category()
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

    df = df.sort_values("date").reset_index(drop=True)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = generate_synthetic_transactions()
    print(path)
