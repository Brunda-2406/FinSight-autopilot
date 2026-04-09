from __future__ import annotations

from pathlib import Path

from finsight.agents import cleaning, eda, forecasting, ingestion
from finsight.utils.io_utils import read_json


def test_agent_5_forecast_schema(sample_transactions_csv: Path, tmp_path: Path, monkeypatch) -> None:
    ingested = tmp_path / "transactions.parquet"
    clean_file = tmp_path / "clean_data.parquet"
    categories_file = tmp_path / "categories.json"
    eda_file = tmp_path / "eda_summary.json"
    forecast_file = tmp_path / "forecast.json"
    chart_dir = tmp_path / "charts"

    monkeypatch.setattr(eda, "CHART_DIR", chart_dir)

    ingestion.run([sample_transactions_csv], output_path=ingested)
    cleaning.run(input_path=ingested, clean_output_path=clean_file, categories_output_path=categories_file)
    eda.run(input_path=clean_file, output_path=eda_file)
    forecasting.run(input_path=eda_file, output_path=forecast_file)

    payload = read_json(forecast_file)
    assert "next_month" in payload
    assert "total_predicted" in payload
    assert "warnings" in payload
    assert isinstance(payload["next_month"], dict)
