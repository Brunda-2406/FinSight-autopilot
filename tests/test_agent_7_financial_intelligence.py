from __future__ import annotations

from pathlib import Path

from finsight.agents import cleaning, eda, financial_intelligence, forecasting, ingestion, risk
from finsight.utils.io_utils import read_json


def test_agent_7_financial_intelligence_schema(sample_transactions_csv: Path, tmp_path: Path, monkeypatch) -> None:
    ingested = tmp_path / "transactions.parquet"
    clean_file = tmp_path / "clean_data.parquet"
    categories_file = tmp_path / "categories.json"
    eda_file = tmp_path / "eda_summary.json"
    risk_file = tmp_path / "risk_score.json"
    forecast_file = tmp_path / "forecast.json"
    fi_file = tmp_path / "financial_intelligence.json"
    chart_dir = tmp_path / "charts"

    monkeypatch.setattr(eda, "CHART_DIR", chart_dir)

    ingestion.run([sample_transactions_csv], output_path=ingested)
    cleaning.run(input_path=ingested, clean_output_path=clean_file, categories_output_path=categories_file)
    eda.run(input_path=clean_file, output_path=eda_file)
    risk.run(clean_data_path=clean_file, eda_summary_path=eda_file, output_path=risk_file)
    forecasting.run(input_path=eda_file, output_path=forecast_file)
    financial_intelligence.run(
        clean_data_path=clean_file,
        risk_score_path=risk_file,
        forecast_path=forecast_file,
        output_path=fi_file,
    )

    payload = read_json(fi_file)

    assert set(payload.keys()) == {"credit_score", "investment_analysis", "recommendations"}

    credit = payload["credit_score"]
    assert 300 <= int(credit["score"]) <= 850
    assert credit["category"] in {"Poor", "Fair", "Good", "Excellent"}
    assert 2 <= len(credit["reasons"]) <= 3

    invest = payload["investment_analysis"]
    assert invest["status"] in {"Good", "Moderate", "Poor"}
    assert isinstance(invest["summary"], str) and len(invest["summary"]) > 0
    assert isinstance(invest["issues"], list) and len(invest["issues"]) >= 1

    recommendations = payload["recommendations"]
    assert isinstance(recommendations, list)
    assert len(recommendations) == 3
    assert all(isinstance(item, str) and item for item in recommendations)


def test_agent_7_with_explicit_investment_file(
    sample_transactions_csv: Path,
    sample_investment_details_csv: Path,
    tmp_path: Path,
    monkeypatch,
) -> None:
    ingested = tmp_path / "transactions.parquet"
    clean_file = tmp_path / "clean_data.parquet"
    categories_file = tmp_path / "categories.json"
    eda_file = tmp_path / "eda_summary.json"
    risk_file = tmp_path / "risk_score.json"
    forecast_file = tmp_path / "forecast.json"
    fi_file = tmp_path / "financial_intelligence.json"
    chart_dir = tmp_path / "charts"

    monkeypatch.setattr(eda, "CHART_DIR", chart_dir)

    ingestion.run([sample_transactions_csv], output_path=ingested)
    cleaning.run(input_path=ingested, clean_output_path=clean_file, categories_output_path=categories_file)
    eda.run(input_path=clean_file, output_path=eda_file)
    risk.run(clean_data_path=clean_file, eda_summary_path=eda_file, output_path=risk_file)
    forecasting.run(input_path=eda_file, output_path=forecast_file)
    financial_intelligence.run(
        clean_data_path=clean_file,
        risk_score_path=risk_file,
        forecast_path=forecast_file,
        investment_file_path=sample_investment_details_csv,
        output_path=fi_file,
    )

    payload = read_json(fi_file)
    invest = payload["investment_analysis"]

    assert invest["status"] in {"Good", "Moderate", "Poor"}
    assert isinstance(invest["summary"], str) and len(invest["summary"]) > 0
    assert isinstance(invest["issues"], list)
    assert len(payload["recommendations"]) == 3
