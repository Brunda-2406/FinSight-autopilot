from __future__ import annotations

from pathlib import Path

from finsight.agents import cleaning, eda, ingestion
from finsight.utils.io_utils import read_json


def test_agent_3_eda_schema(sample_transactions_csv: Path, tmp_path: Path, monkeypatch) -> None:
    ingested = tmp_path / "transactions.parquet"
    clean_file = tmp_path / "clean_data.parquet"
    categories_file = tmp_path / "categories.json"
    eda_file = tmp_path / "eda_summary.json"
    chart_dir = tmp_path / "charts"

    monkeypatch.setattr(eda, "CHART_DIR", chart_dir)

    ingestion.run([sample_transactions_csv], output_path=ingested)
    cleaning.run(input_path=ingested, clean_output_path=clean_file, categories_output_path=categories_file)
    eda.run(input_path=clean_file, output_path=eda_file)

    payload = read_json(eda_file)
    assert "monthly_totals" in payload
    assert "spikes" in payload
    assert "top_categories" in payload
    assert "net_savings_per_month" in payload

    assert (chart_dir / "spending_bar.png").exists()
    assert (chart_dir / "trend_line.png").exists()
    assert (chart_dir / "correlation_heatmap.png").exists()
