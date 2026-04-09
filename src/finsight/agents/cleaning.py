from __future__ import annotations

from pathlib import Path

import pandas as pd

from finsight.config import CATEGORIES_FILE, CATEGORY_KEYWORDS, CLEAN_DATA_FILE, TRANSACTIONS_FILE, ensure_output_dirs
from finsight.utils.io_utils import write_json
from finsight.utils.text_utils import assign_category, category_template_counts, normalize_description


def run(
    input_path: Path = TRANSACTIONS_FILE,
    clean_output_path: Path = CLEAN_DATA_FILE,
    categories_output_path: Path = CATEGORIES_FILE,
) -> dict[str, str]:
    ensure_output_dirs()
    df = pd.read_parquet(input_path)

    if df.empty:
        raise ValueError("Ingestion output is empty. Cannot continue to cleaning agent.")

    df["description"] = df["description"].fillna("Unknown").astype(str)
    df = df.dropna(subset=["amount"]).copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    df = df.drop_duplicates(subset=["date", "amount", "description"])

    q1 = df["amount"].quantile(0.25)
    q3 = df["amount"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df["is_outlier"] = ~df["amount"].between(lower, upper)

    df["description"] = df["description"].apply(normalize_description)
    df["category"] = df["description"].apply(assign_category)

    df.to_parquet(clean_output_path, index=False)

    counts = category_template_counts()
    for category, value in df["category"].value_counts().to_dict().items():
        counts[category] = int(value)

    categories_payload = {
        "counts": counts,
        "keyword_rules": CATEGORY_KEYWORDS,
    }
    write_json(categories_output_path, categories_payload)

    return {
        "clean_data": str(clean_output_path),
        "categories": str(categories_output_path),
    }
