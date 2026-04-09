from __future__ import annotations

import os
import time
from typing import Any

import requests


API_BASE_URL = os.getenv("FINSIGHT_DASHBOARD_API", "http://localhost:8000")
PUSH_URL = os.getenv("POWERBI_PUSH_URL", "")
REFRESH_SECONDS = int(os.getenv("POWERBI_PUSH_INTERVAL_SECONDS", "30"))


def _fetch_monthly_spending() -> list[dict[str, Any]]:
    response = requests.get(f"{API_BASE_URL}/api/monthly-spending", timeout=15)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, list):
        return payload
    return []


def push_to_powerbi() -> None:
    if not PUSH_URL:
        raise RuntimeError("Set POWERBI_PUSH_URL before running push_to_powerbi.py")

    data = _fetch_monthly_spending()
    if not data:
        print("[Push] No records available to push yet.")
        return

    response = requests.post(PUSH_URL, json=data, timeout=20)
    response.raise_for_status()
    print(f"[Push] Sent {len(data)} records to Power BI streaming dataset.")


def main() -> None:
    if not PUSH_URL:
        print("POWERBI_PUSH_URL is not set. Exiting without push loop.")
        return

    while True:
        try:
            push_to_powerbi()
        except Exception as exc:  # pragma: no cover - runtime network behavior
            print(f"[Push] Error: {exc}")
        time.sleep(max(5, REFRESH_SECONDS))


if __name__ == "__main__":
    main()
