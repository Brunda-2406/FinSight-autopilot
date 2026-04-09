from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Iterable

from finsight.agents import cleaning, eda, financial_intelligence, forecasting, ingestion, insights, risk
from finsight.config import (
    CLEAN_DATA_FILE,
    CATEGORIES_FILE,
    EDA_SUMMARY_FILE,
    FINANCIAL_INTELLIGENCE_FILE,
    FORECAST_FILE,
    INSIGHTS_FILE,
    PIPELINE_LOG_FILE,
    REPORT_FILE,
    RISK_SCORE_FILE,
    TRANSACTIONS_FILE,
    ensure_output_dirs,
)
from finsight.data.synthetic import generate_synthetic_transactions


StatusCallback = Callable[[int, int, str, str, str], None]


def _write_log(agent_name: str, status: str, attempt: int, detail: str) -> None:
    ensure_output_dirs()
    event = {
        "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "agent": agent_name,
        "status": status,
        "attempt": attempt,
        "detail": detail,
    }
    with PIPELINE_LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")


def _run_with_retry(
    step_index: int,
    total_steps: int,
    name: str,
    fn: Callable[[], object],
    retries: int,
    callback: StatusCallback | None = None,
) -> object:
    for attempt in range(1, retries + 2):
        if callback:
            callback(step_index, total_steps, name, "running", f"Attempt {attempt}")
        _write_log(name, "running", attempt, "Started")
        try:
            result = fn()
            _write_log(name, "success", attempt, "Completed")
            if callback:
                callback(step_index, total_steps, name, "success", "Completed")
            return result
        except Exception as exc:  # pragma: no cover - retry branch
            _write_log(name, "failure", attempt, str(exc))
            if attempt > retries:
                if callback:
                    callback(step_index, total_steps, name, "failed", str(exc))
                raise
            if callback:
                callback(step_index, total_steps, name, "retrying", str(exc))

    raise RuntimeError(f"Step failed unexpectedly: {name}")


def run_pipeline(
    input_files: Iterable[str | Path] | None = None,
    investment_file: str | Path | None = None,
    retries: int = 2,
    callback: StatusCallback | None = None,
) -> dict[str, str]:
    ensure_output_dirs()

    source_files = [Path(item) for item in (input_files or [])]
    if not source_files:
        synthetic_path = generate_synthetic_transactions()
        source_files = [synthetic_path]

    steps: list[tuple[str, Callable[[], object]]] = [
        (
            "Agent 1 - Ingestion",
            lambda: ingestion.run(source_files, output_path=TRANSACTIONS_FILE),
        ),
        (
            "Agent 2 - Cleaning & Categorization",
            lambda: cleaning.run(
                input_path=TRANSACTIONS_FILE,
                clean_output_path=CLEAN_DATA_FILE,
                categories_output_path=CATEGORIES_FILE,
            ),
        ),
        (
            "Agent 3 - EDA & Pattern Detection",
            lambda: eda.run(input_path=CLEAN_DATA_FILE, output_path=EDA_SUMMARY_FILE),
        ),
        (
            "Agent 4 - Risk Scoring",
            lambda: risk.run(
                clean_data_path=CLEAN_DATA_FILE,
                eda_summary_path=EDA_SUMMARY_FILE,
                output_path=RISK_SCORE_FILE,
            ),
        ),
        (
            "Agent 5 - Forecasting",
            lambda: forecasting.run(input_path=EDA_SUMMARY_FILE, output_path=FORECAST_FILE),
        ),
        (
            "Agent 6 - Insight & Report",
            lambda: insights.run(
                eda_summary_path=EDA_SUMMARY_FILE,
                risk_score_path=RISK_SCORE_FILE,
                forecast_path=FORECAST_FILE,
                insights_output_path=INSIGHTS_FILE,
                report_output_path=REPORT_FILE,
            ),
        ),
        (
            "Agent 7 - Financial Intelligence",
            lambda: financial_intelligence.run(
                clean_data_path=CLEAN_DATA_FILE,
                risk_score_path=RISK_SCORE_FILE,
                forecast_path=FORECAST_FILE,
                investment_file_path=Path(investment_file) if investment_file else None,
                output_path=FINANCIAL_INTELLIGENCE_FILE,
            ),
        ),
    ]

    total_steps = len(steps)
    for idx, (name, fn) in enumerate(steps, start=1):
        _run_with_retry(idx, total_steps, name, fn, retries=retries, callback=callback)

    return {
        "transactions": str(TRANSACTIONS_FILE),
        "clean_data": str(CLEAN_DATA_FILE),
        "categories": str(CATEGORIES_FILE),
        "eda_summary": str(EDA_SUMMARY_FILE),
        "risk_score": str(RISK_SCORE_FILE),
        "forecast": str(FORECAST_FILE),
        "insights": str(INSIGHTS_FILE),
        "financial_intelligence": str(FINANCIAL_INTELLIGENCE_FILE),
        "report": str(REPORT_FILE),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinSight Autopilot pipeline.")
    parser.add_argument("--inputs", nargs="*", help="Input CSV/JSON/PDF files")
    parser.add_argument("--investment-file", type=str, default=None, help="Optional investment details file")
    parser.add_argument("--retries", type=int, default=2, help="Retry count per agent")
    args = parser.parse_args()

    outputs = run_pipeline(input_files=args.inputs, investment_file=args.investment_file, retries=args.retries)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
