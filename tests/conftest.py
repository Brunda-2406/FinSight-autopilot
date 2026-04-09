from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@pytest.fixture()
def sample_transactions_csv(tmp_path: Path) -> Path:
    records = []
    months = pd.period_range("2025-01", "2025-06", freq="M")
    for month in months:
        month_start = pd.Timestamp(month.start_time)
        records.extend(
            [
                {
                    "date": (month_start + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                    "description": "Salary credited",
                    "amount": 60000.0,
                    "currency": "INR",
                },
                {
                    "date": (month_start + pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
                    "description": "Monthly house rent",
                    "amount": -18000.0,
                    "currency": "INR",
                },
                {
                    "date": (month_start + pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
                    "description": "Swiggy order",
                    "amount": -1800.0,
                    "currency": "INR",
                },
                {
                    "date": (month_start + pd.Timedelta(days=9)).strftime("%Y-%m-%d"),
                    "description": "HDFC EMI payment",
                    "amount": -7000.0,
                    "currency": "INR",
                },
                {
                    "date": (month_start + pd.Timedelta(days=12)).strftime("%Y-%m-%d"),
                    "description": "Electricity bill",
                    "amount": -2500.0,
                    "currency": "INR",
                },
                {
                    "date": (month_start + pd.Timedelta(days=15)).strftime("%Y-%m-%d"),
                    "description": "Uber ride",
                    "amount": -900.0,
                    "currency": "INR",
                },
                {
                    "date": (month_start + pd.Timedelta(days=18)).strftime("%Y-%m-%d"),
                    "description": "Amazon shopping",
                    "amount": -3000.0,
                    "currency": "INR",
                },
                {
                    "date": (month_start + pd.Timedelta(days=21)).strftime("%Y-%m-%d"),
                    "description": "Spotify subscription",
                    "amount": -299.0,
                    "currency": "INR",
                },
                {
                    "date": (month_start + pd.Timedelta(days=24)).strftime("%Y-%m-%d"),
                    "description": "Pharmacy bill",
                    "amount": -1200.0,
                    "currency": "INR",
                },
            ]
        )

    df = pd.DataFrame(records)
    file_path = tmp_path / "sample_transactions.csv"
    df.to_csv(file_path, index=False)
    return file_path


@pytest.fixture()
def arbitrary_schema_csv(tmp_path: Path) -> Path:
    rows = []
    for idx in range(240):
        rows.append(
            {
                "alpha_label": f"segment_{idx % 7}",
                "beta_metric": float((idx % 40) * 13 + 75),
                "gamma_score": float((idx % 17) * 9 + 15),
                "zeta_notes": "row_info_" + str(idx % 11),
            }
        )

    df = pd.DataFrame(rows)
    file_path = tmp_path / "arbitrary_schema.csv"
    df.to_csv(file_path, index=False)
    return file_path
