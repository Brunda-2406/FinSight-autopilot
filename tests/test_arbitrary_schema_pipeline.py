from __future__ import annotations

from pathlib import Path

from finsight.agents import cleaning, eda, financial_intelligence, forecasting, ingestion, insights, risk
from finsight.utils.io_utils import read_json


def test_pipeline_with_arbitrary_schema_input(arbitrary_schema_csv: Path, tmp_path: Path, monkeypatch) -> None:
    ingested = tmp_path / "transactions.parquet"
    clean_file = tmp_path / "clean_data.parquet"
    categories_file = tmp_path / "categories.json"
    eda_file = tmp_path / "eda_summary.json"
    risk_file = tmp_path / "risk_score.json"
    forecast_file = tmp_path / "forecast.json"
    insights_file = tmp_path / "insights.json"
    financial_intelligence_file = tmp_path / "financial_intelligence.json"
    report_file = tmp_path / "report.pdf"
    chart_dir = tmp_path / "charts"

    monkeypatch.setattr(eda, "CHART_DIR", chart_dir)
    monkeypatch.setattr(insights, "CHART_DIR", chart_dir)

    ingestion.run([arbitrary_schema_csv], output_path=ingested)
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
    financial_intelligence.run(
        clean_data_path=clean_file,
        risk_score_path=risk_file,
        forecast_path=forecast_file,
        output_path=financial_intelligence_file,
    )

    assert ingested.exists()
    assert clean_file.exists()
    assert categories_file.exists()
    assert eda_file.exists()
    assert risk_file.exists()
    assert forecast_file.exists()
    assert insights_file.exists()
    assert financial_intelligence_file.exists()
    assert report_file.exists()

    eda_payload = read_json(eda_file)
    risk_payload = read_json(risk_file)
    forecast_payload = read_json(forecast_file)
    insights_payload = read_json(insights_file)
    intelligence_payload = read_json(financial_intelligence_file)

    assert "monthly_totals" in eda_payload
    assert "score" in risk_payload
    assert "next_month" in forecast_payload
    assert "summary_paragraphs" in insights_payload
    assert set(intelligence_payload.keys()) == {"credit_score", "investment_analysis", "recommendations"}
