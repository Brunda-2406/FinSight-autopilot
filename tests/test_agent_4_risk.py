from __future__ import annotations

from pathlib import Path

from finsight.agents import cleaning, eda, ingestion, risk
from finsight.utils.io_utils import read_json


def test_agent_4_risk_schema(sample_transactions_csv: Path, tmp_path: Path, monkeypatch) -> None:
    ingested = tmp_path / "transactions.parquet"
    clean_file = tmp_path / "clean_data.parquet"
    categories_file = tmp_path / "categories.json"
    eda_file = tmp_path / "eda_summary.json"
    risk_file = tmp_path / "risk_score.json"
    chart_dir = tmp_path / "charts"

    monkeypatch.setattr(eda, "CHART_DIR", chart_dir)

    ingestion.run([sample_transactions_csv], output_path=ingested)
    cleaning.run(input_path=ingested, clean_output_path=clean_file, categories_output_path=categories_file)
    eda.run(input_path=clean_file, output_path=eda_file)
    risk.run(clean_data_path=clean_file, eda_summary_path=eda_file, output_path=risk_file)

    payload = read_json(risk_file)
    required = {"score", "label", "debt_ratio", "savings_rate", "volatility", "overspend_count"}
    assert required.issubset(payload.keys())
    assert 0 <= payload["score"] <= 100
