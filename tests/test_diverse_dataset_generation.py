from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from finsight.data.synthetic import generate_diverse_datasets


def test_generate_diverse_datasets_has_multiple_schemas(tmp_path: Path) -> None:
    manifest_path = generate_diverse_datasets(output_dir=tmp_path)
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest) >= 12

    schemas = {item["schema"] for item in manifest}
    assert schemas == {"canonical", "ledger", "consumer_json", "corporate_ops"}

    sample_ledger = next(item for item in manifest if item["schema"] == "ledger")
    ledger_df = pd.read_csv(sample_ledger["path"])
    assert {"posted_on", "merchant_note", "debit_inr", "credit_inr", "currency_code"}.issubset(ledger_df.columns)

    sample_corp = next(item for item in manifest if item["schema"] == "corporate_ops")
    corp_df = pd.read_excel(sample_corp["path"])
    assert {"txn_timestamp", "counterparty", "value_rupees", "ops_team"}.issubset(corp_df.columns)
