from __future__ import annotations

from pathlib import Path

from finsight.agents import cleaning, eda, forecasting, ingestion, insights, risk
from finsight.utils.io_utils import read_json


def test_agent_6_insights_schema(sample_transactions_csv: Path, tmp_path: Path, monkeypatch) -> None:
    ingested = tmp_path / "transactions.parquet"
    clean_file = tmp_path / "clean_data.parquet"
    categories_file = tmp_path / "categories.json"
    eda_file = tmp_path / "eda_summary.json"
    risk_file = tmp_path / "risk_score.json"
    forecast_file = tmp_path / "forecast.json"
    insights_file = tmp_path / "insights.json"
    report_file = tmp_path / "report.pdf"
    chart_dir = tmp_path / "charts"

    monkeypatch.setattr(eda, "CHART_DIR", chart_dir)
    monkeypatch.setattr(insights, "CHART_DIR", chart_dir)

    ingestion.run([sample_transactions_csv], output_path=ingested)
    cleaning.run(input_path=ingested, clean_output_path=clean_file, categories_output_path=categories_file)
    eda.run(input_path=clean_file, output_path=eda_file)
    risk.run(clean_data_path=clean_file, eda_summary_path=eda_file, output_path=risk_file)
    forecasting.run(input_path=eda_file, output_path=forecast_file)
    insights.run(
        eda_summary_path=eda_file,
        risk_score_path=risk_file,
        forecast_path=forecast_file,
        insights_output_path=insights_file,
        report_output_path=report_file,
    )

    payload = read_json(insights_file)
    assert "summary_paragraphs" in payload
    assert "recommendations" in payload
    assert len(payload["summary_paragraphs"]) >= 3
    assert len(payload["recommendations"]) >= 3
    assert report_file.exists()
