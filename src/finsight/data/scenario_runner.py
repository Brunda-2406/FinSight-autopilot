from __future__ import annotations

import json
import shutil
from pathlib import Path

from finsight.config import (
    CLEAN_DATA_FILE,
    CATEGORIES_FILE,
    EDA_SUMMARY_FILE,
    FINANCIAL_INTELLIGENCE_FILE,
    FORECAST_FILE,
    INSIGHTS_FILE,
    OUTPUT_DIR,
    REPORT_FILE,
    RISK_SCORE_FILE,
    TRANSACTIONS_FILE,
)
from finsight.data.synthetic import generate_diverse_datasets
from finsight.pipeline import run_pipeline
from finsight.utils.io_utils import read_json


def _snapshot_outputs(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    artifacts = [
        TRANSACTIONS_FILE,
        CLEAN_DATA_FILE,
        CATEGORIES_FILE,
        EDA_SUMMARY_FILE,
        RISK_SCORE_FILE,
        FORECAST_FILE,
        INSIGHTS_FILE,
        FINANCIAL_INTELLIGENCE_FILE,
        REPORT_FILE,
    ]
    for artifact in artifacts:
        if artifact.exists():
            shutil.copy2(artifact, target_dir / artifact.name)


def run_scenarios() -> Path:
    manifest_path = generate_diverse_datasets()
    datasets = json.loads(manifest_path.read_text(encoding="utf-8"))

    runs_root = OUTPUT_DIR / "scenario_runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    summary: list[dict[str, object]] = []

    for item in datasets:
        dataset_path = Path(item["path"])
        run_pipeline(input_files=[dataset_path])

        risk = read_json(RISK_SCORE_FILE)
        forecast = read_json(FORECAST_FILE)
        insights = read_json(INSIGHTS_FILE)
        financial_intelligence = read_json(FINANCIAL_INTELLIGENCE_FILE)

        run_name = dataset_path.stem
        run_dir = runs_root / run_name
        _snapshot_outputs(run_dir)

        summary.append(
            {
                "dataset": dataset_path.name,
                "scenario": item["scenario"],
                "schema": item["schema"],
                "risk_score": risk.get("score"),
                "risk_label": risk.get("label"),
                "total_predicted": forecast.get("total_predicted"),
                "top_recommendation": (insights.get("recommendations") or [{}])[0].get("recommendation"),
                "credit_score": (financial_intelligence.get("credit_score") or {}).get("score"),
                "credit_category": (financial_intelligence.get("credit_score") or {}).get("category"),
                "investment_status": (financial_intelligence.get("investment_analysis") or {}).get("status"),
                "insights_model": insights.get("model"),
                "artifacts_dir": str(run_dir),
            }
        )

    summary_path = runs_root / "scenario_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path


if __name__ == "__main__":
    path = run_scenarios()
    print(path)
