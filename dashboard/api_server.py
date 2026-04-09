from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

try:  # pragma: no cover - runtime import path depends on how uvicorn is launched
    from dashboard.watcher import data_changed, start_watcher
except Exception:  # pragma: no cover
    from watcher import data_changed, start_watcher


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory data store for dashboard endpoints.
store: dict[str, Any] = {}
_watcher = None


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        print(f"[API] JSON load error for {path.name}: {exc}")
        return default


def load_all_data() -> None:
    try:
        clean_data_path = OUTPUT_DIR / "clean_data.parquet"
        if clean_data_path.exists():
            store["transactions"] = pd.read_parquet(clean_data_path).to_dict("records")
        else:
            store["transactions"] = []

        store["eda"] = _load_json(OUTPUT_DIR / "eda_summary.json", {})
        store["risk"] = _load_json(OUTPUT_DIR / "risk_score.json", {})
        store["forecast"] = _load_json(OUTPUT_DIR / "forecast.json", {})
        store["insights"] = _load_json(OUTPUT_DIR / "insights.json", {})
        print("[API] Data reloaded into memory.")
    except Exception as exc:
        print(f"[API] Load error: {exc}")


def watch_loop() -> None:
    while True:
        data_changed.wait()
        load_all_data()
        data_changed.clear()


@app.on_event("startup")
def startup_event() -> None:
    global _watcher
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    thread = threading.Thread(target=watch_loop, daemon=True)
    thread.start()

    _watcher = start_watcher(str(OUTPUT_DIR))
    load_all_data()


@app.on_event("shutdown")
def shutdown_event() -> None:
    global _watcher
    if _watcher is not None:
        _watcher.stop()
        _watcher.join(timeout=3)
        _watcher = None


@app.get("/api/transactions")
def get_transactions() -> list[dict[str, Any]]:
    return store.get("transactions", [])


@app.get("/api/monthly-spending")
def get_monthly_spending() -> list[dict[str, Any]]:
    eda = store.get("eda", {})
    rows: list[dict[str, Any]] = []
    for category, months in eda.get("monthly_totals", {}).items():
        for month, amount in months.items():
            rows.append({"category": category, "month": month, "amount": amount})
    return rows


@app.get("/api/risk")
def get_risk() -> dict[str, Any]:
    return store.get("risk", {})


@app.get("/api/forecast")
def get_forecast() -> list[dict[str, Any]]:
    forecast_payload = store.get("forecast", {})
    rows: list[dict[str, Any]] = []
    for category, amount in forecast_payload.get("next_month", {}).items():
        rows.append({"category": category, "predicted_amount": amount})
    return rows


@app.get("/api/top-categories")
def get_top_categories() -> list[dict[str, Any]]:
    eda = store.get("eda", {})
    return eda.get("top_categories", [])


@app.get("/api/net-savings")
def get_net_savings() -> list[dict[str, Any]]:
    eda = store.get("eda", {})
    rows: list[dict[str, Any]] = []
    for month, amount in eda.get("net_savings_per_month", {}).items():
        rows.append({"month": month, "net_savings": amount})
    return rows


@app.get("/api/insights")
def get_insights() -> dict[str, Any]:
    return store.get("insights", {})


@app.get("/api/dashboard")
def get_full_dashboard() -> dict[str, Any]:
    return {
        "transactions": get_transactions(),
        "monthly_spending": get_monthly_spending(),
        "risk": get_risk(),
        "forecast": get_forecast(),
        "top_categories": get_top_categories(),
        "net_savings": get_net_savings(),
        "insights": get_insights(),
    }
