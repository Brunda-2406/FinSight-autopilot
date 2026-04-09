from __future__ import annotations

from pathlib import Path

import pandas as pd

from finsight.agents import ingestion


def test_agent_1_ingestion_schema(sample_transactions_csv: Path, tmp_path: Path) -> None:
    output_path = tmp_path / "transactions.parquet"
    ingestion.run([sample_transactions_csv], output_path=output_path)

    assert output_path.exists()
    df = pd.read_parquet(output_path)

    assert list(df.columns) == ["date", "description", "amount", "currency", "source"]
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert pd.api.types.is_float_dtype(df["amount"])
    assert pd.api.types.is_string_dtype(df["description"])


def test_agent_1_ingestion_arbitrary_schema(arbitrary_schema_csv: Path, tmp_path: Path) -> None:
    output_path = tmp_path / "transactions_from_arbitrary.parquet"
    ingestion.run([arbitrary_schema_csv], output_path=output_path)

    assert output_path.exists()
    df = pd.read_parquet(output_path)

    assert list(df.columns) == ["date", "description", "amount", "currency", "source"]
    assert df["date"].notna().all()
    assert df["description"].astype(str).str.len().gt(0).all()
    assert df["amount"].notna().all()
    assert (df["amount"] > 0).any()
    assert (df["amount"] < 0).any()
