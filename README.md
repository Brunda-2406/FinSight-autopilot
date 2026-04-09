# FinSight Autopilot

End-to-end autonomous personal finance intelligence pipeline with 7 chained agents and a Streamlit dashboard.

## LLM provider setup

- Preferred: Groq (set `GROQ_API_KEY` and optional `GROQ_MODEL` in `.env`)
- Secondary: Anthropic (set `ANTHROPIC_API_KEY` in `.env`)
- If neither key is set, Agent 6 uses a built-in rule-based fallback.

## Quick start

1. Install dependencies:
   - `c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m pip install -r requirements.txt`
2. Generate demo data:
   - `$env:PYTHONPATH = "src"; c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m finsight.data.synthetic`
   - This now creates multiple scenario datasets with different schemas and writes a manifest at `sample_data/diverse_datasets/manifest.json`.
3. Run the pipeline:
   - `$env:PYTHONPATH = "src"; c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m finsight.pipeline --inputs sample_data/synthetic_transactions.csv`
   - Optional investment details input:
     - `$env:PYTHONPATH = "src"; c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m finsight.pipeline --inputs sample_data/synthetic_transactions.csv --investment-file sample_data/investment_details_sample.csv`
4. Launch dashboard:
   - `c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m streamlit run app.py`
5. Run tests:
   - `c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m pytest`

## Scenario-specific insights (multi-dataset)

1. Generate and run all diverse datasets through the full 7-agent pipeline:
   - `$env:PYTHONPATH = "src"; c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m finsight.data.scenario_runner`
2. Review per-dataset outputs under:
   - `outputs/scenario_runs/<dataset_name>/`
3. Review consolidated summary:
   - `outputs/scenario_runs/scenario_summary.json`

## Output artifacts

- `outputs/transactions.parquet`
- `outputs/clean_data.parquet`
- `outputs/categories.json`
- `outputs/eda_summary.json`
- `outputs/risk_score.json`
- `outputs/forecast.json`
- `outputs/insights.json`
- `outputs/financial_intelligence.json`
- `outputs/report.pdf`
- `outputs/charts/*.png`
- `outputs/pipeline_state_log.jsonl`

## Financial Intelligence JSON

`outputs/financial_intelligence.json` contains:

- Credit score (300-850), category, and reasons
- Investment quality analysis (Good/Moderate/Poor)
- 3 smart recommendations aligned with risk profile

## Investment sample file

- Upload-ready sample file:
   - `sample_data/investment_details_sample.csv`
- Flexible columns are supported. Typical fields include:
   - investment type (e.g., asset_class)
   - invested amount (e.g., principal_amount)
   - current value or returns (e.g., current_value / annual_return_pct)
   - risk level (e.g., risk_band)
