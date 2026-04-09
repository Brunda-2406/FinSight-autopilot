# FinSight Autopilot

End-to-end autonomous personal finance intelligence pipeline with 6 chained agents and a Streamlit dashboard.

## LLM provider setup

- Preferred: Groq (set `GROQ_API_KEY` and optional `GROQ_MODEL` in `.env`)
- Secondary: Anthropic (set `ANTHROPIC_API_KEY` in `.env`)
- If neither key is set, Agent 6 uses a built-in rule-based fallback.

## Quick start

1. Install dependencies:
   - `c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m pip install -r requirements.txt`
2. Generate demo data:
   - `$env:PYTHONPATH = "src"; c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m finsight.data.synthetic`
3. Run the pipeline:
   - `$env:PYTHONPATH = "src"; c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m finsight.pipeline --inputs sample_data/synthetic_transactions.csv`
4. Launch dashboard:
   - `c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m streamlit run app.py`
5. Run tests:
   - `c:/Users/Brunda/Projects/finsight-autopilot/.venv/Scripts/python.exe -m pytest`

## Output artifacts

- `outputs/transactions.parquet`
- `outputs/clean_data.parquet`
- `outputs/categories.json`
- `outputs/eda_summary.json`
- `outputs/risk_score.json`
- `outputs/forecast.json`
- `outputs/insights.json`
- `outputs/report.pdf`
- `outputs/charts/*.png`
- `outputs/pipeline_state_log.jsonl`
