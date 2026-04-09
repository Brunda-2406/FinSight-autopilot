from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
SAMPLE_DIR = ROOT_DIR / "sample_data"

TRANSACTIONS_FILE = OUTPUT_DIR / "transactions.parquet"
CLEAN_DATA_FILE = OUTPUT_DIR / "clean_data.parquet"
CATEGORIES_FILE = OUTPUT_DIR / "categories.json"
EDA_SUMMARY_FILE = OUTPUT_DIR / "eda_summary.json"
RISK_SCORE_FILE = OUTPUT_DIR / "risk_score.json"
FORECAST_FILE = OUTPUT_DIR / "forecast.json"
INSIGHTS_FILE = OUTPUT_DIR / "insights.json"
FINANCIAL_INTELLIGENCE_FILE = OUTPUT_DIR / "financial_intelligence.json"
REPORT_FILE = OUTPUT_DIR / "report.pdf"
PIPELINE_LOG_FILE = OUTPUT_DIR / "pipeline_state_log.jsonl"

DEFAULT_CURRENCY = "INR"
CURRENCY_SYMBOL_MAP = {
    "INR": "INR",
    "Rs": "INR",
    "₹": "INR",
    "$": "USD",
    "USD": "USD",
    "€": "EUR",
    "EUR": "EUR",
    "£": "GBP",
    "GBP": "GBP",
}

CATEGORIES = [
    "Food",
    "Rent",
    "EMI",
    "Subscriptions",
    "Transport",
    "Shopping",
    "Healthcare",
    "Utilities",
    "Income",
    "Other",
]

CATEGORY_KEYWORDS = {
    "Food": ["swiggy", "zomato", "restaurant", "cafe", "grocery", "groceries", "dining"],
    "Rent": ["rent", "landlord", "lease"],
    "EMI": ["emi", "loan", "hdfc", "icici", "repayment"],
    "Subscriptions": ["netflix", "spotify", "amazon prime", "hotstar", "subscription"],
    "Transport": ["uber", "ola", "fuel", "petrol", "diesel", "metro", "bus", "train"],
    "Shopping": ["amazon", "flipkart", "myntra", "shopping", "store"],
    "Healthcare": ["pharmacy", "hospital", "clinic", "medicine", "health"],
    "Utilities": ["electricity", "water", "gas", "broadband", "wifi", "internet", "utility"],
    "Income": ["salary", "income", "bonus", "credited", "interest"],
}


def ensure_output_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
