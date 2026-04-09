from __future__ import annotations

from pathlib import Path

import pandas as pd

from finsight.agents import cleaning, ingestion
from finsight.utils.io_utils import read_json


def test_agent_2_cleaning_schema(sample_transactions_csv: Path, tmp_path: Path) -> None:
    ingested = tmp_path / "transactions.parquet"
    clean_file = tmp_path / "clean_data.parquet"
    categories_file = tmp_path / "categories.json"

    ingestion.run([sample_transactions_csv], output_path=ingested)
    outputs = cleaning.run(
        input_path=ingested,
        clean_output_path=clean_file,
        categories_output_path=categories_file,
    )

    assert Path(outputs["clean_data"]).exists()
    assert Path(outputs["categories"]).exists()

    clean_df = pd.read_parquet(clean_file)
    assert {"category", "is_outlier", "description", "amount", "date"}.issubset(clean_df.columns)

    categories = read_json(categories_file)
    assert "counts" in categories
    assert "keyword_rules" in categories
