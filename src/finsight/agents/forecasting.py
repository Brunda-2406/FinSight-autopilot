from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd

from finsight.config import EDA_SUMMARY_FILE, FORECAST_FILE, ensure_output_dirs
from finsight.utils.io_utils import read_json, write_json

try:
    prophet_module = importlib.import_module("prophet")
    Prophet = getattr(prophet_module, "Prophet", None)
except Exception:  # pragma: no cover - optional dependency
    Prophet = None


def _predict_with_prophet(series: pd.Series) -> float:
    model_input = pd.DataFrame(
        {
            "ds": pd.to_datetime(series.index + "-01"),
            "y": series.values,
        }
    )

    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=False,
        yearly_seasonality=False,
    )
    model.fit(model_input)
    future = model.make_future_dataframe(periods=1, freq="MS")
    forecast_df = model.predict(future)
    predicted = float(forecast_df.iloc[-1]["yhat"])
    return max(predicted, 0.0)


def run(input_path: Path = EDA_SUMMARY_FILE, output_path: Path = FORECAST_FILE) -> Path:
    ensure_output_dirs()
    eda_summary = read_json(input_path)

    monthly_totals: dict[str, dict[str, float]] = eda_summary.get("monthly_totals", {})
    predictions: dict[str, float] = {}
    warnings: list[dict[str, float | str]] = []
    model_backend: dict[str, str] = {}

    for category, month_map in monthly_totals.items():
        if category == "Income":
            continue

        if not month_map:
            continue

        series = pd.Series({month: float(value) for month, value in month_map.items()}).sort_index()
        current = float(series.iloc[-1])

        if len(series) >= 3 and Prophet is not None:
            try:
                predicted = _predict_with_prophet(series)
                backend = "prophet"
            except Exception:
                predicted = float(series.tail(3).mean())
                backend = "moving_average_3m_fallback"
        else:
            predicted = float(series.tail(3).mean())
            backend = "moving_average_3m"

        predicted = max(predicted, 0.0)
        predictions[category] = round(predicted, 2)
        model_backend[category] = backend

        if current > 0 and predicted > current * 1.2:
            pct_increase = ((predicted - current) / current) * 100
            warnings.append(
                {
                    "category": category,
                    "current": round(current, 2),
                    "predicted": round(predicted, 2),
                    "pct_increase": round(pct_increase, 2),
                }
            )

    payload = {
        "next_month": predictions,
        "total_predicted": round(float(sum(predictions.values())), 2),
        "warnings": warnings,
        "model_backend": model_backend,
    }

    write_json(output_path, payload)
    return output_path
