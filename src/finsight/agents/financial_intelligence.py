from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from finsight.config import CLEAN_DATA_FILE, FINANCIAL_INTELLIGENCE_FILE, FORECAST_FILE, RISK_SCORE_FILE, ensure_output_dirs
from finsight.utils.io_utils import read_json, write_json


_INVESTMENT_KEYWORDS: dict[str, list[str]] = {
    "FD": ["fd", "fixed deposit", "recurring deposit", "rd"],
    "Mutual Funds": ["mutual fund", "sip", "index fund", "etf"],
    "Stocks": ["stock", "equity", "shares", "zerodha", "groww", "kite", "brokerage"],
    "Crypto": ["crypto", "bitcoin", "btc", "eth", "usdt"],
    "Retirement": ["ppf", "epf", "nps", "retirement"],
}

_TYPE_RISK = {
    "FD": "Low",
    "Mutual Funds": "Medium",
    "Stocks": "High",
    "Crypto": "High",
    "Retirement": "Low",
}

_TYPE_ALIASES = {
    "investment_type",
    "asset_type",
    "type",
    "instrument",
    "category",
    "scheme",
    "product",
    "asset_class",
}
_AMOUNT_ALIASES = {
    "amount_invested",
    "invested_amount",
    "investment_amount",
    "principal",
    "principal_amount",
    "amount",
    "buy_value",
}
_CURRENT_VALUE_ALIASES = {
    "current_value",
    "market_value",
    "current_amount",
    "present_value",
    "valuation",
}
_RETURN_ALIASES = {
    "returns",
    "return",
    "roi",
    "xirr",
    "return_pct",
    "annual_return_pct",
    "profit",
    "gain",
    "pnl",
}
_RISK_ALIASES = {
    "risk_level",
    "risk",
    "risk_profile",
    "risk_band",
    "volatility",
    "volatility_score",
}


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _credit_category(score: int) -> str:
    if score <= 550:
        return "Poor"
    if score <= 650:
        return "Fair"
    if score <= 750:
        return "Good"
    return "Excellent"


def _risk_profile(risk_score: float) -> str:
    if risk_score <= 33:
        return "low"
    if risk_score <= 66:
        return "medium"
    return "high"


def _normalize_col(name: object) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def _parse_numeric(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)

    text = str(value).strip()
    if not text:
        return None

    text = text.replace(",", "").replace("INR", "").replace("Rs", "").replace("₹", "")
    text = text.replace("%", "")
    try:
        return float(text)
    except ValueError:
        return None


def _extract_json_records(payload: object) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        if "investments" in payload and isinstance(payload["investments"], list):
            return [item for item in payload["investments"] if isinstance(item, dict)]
        if "records" in payload and isinstance(payload["records"], list):
            return [item for item in payload["records"] if isinstance(item, dict)]
        for value in payload.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return [item for item in value if isinstance(item, dict)]
        return [payload]
    return []


def _load_investment_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path, sep=None, engine="python")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return pd.DataFrame(_extract_json_records(payload))
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported investment file type: {path.suffix}")


def _infer_column(columns: list[str], aliases: set[str]) -> str | None:
    normalized = {_normalize_col(col): col for col in columns}

    for key, original in normalized.items():
        if key in aliases:
            return original

    for key, original in normalized.items():
        if any(alias in key for alias in aliases):
            return original

    return None


def _infer_text_column(df: pd.DataFrame) -> str | None:
    candidates: list[tuple[float, str]] = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            continue
        nn = series.dropna()
        if nn.empty:
            continue
        uniqueness = float(nn.astype(str).nunique()) / max(float(len(nn)), 1.0)
        score = uniqueness * 100.0
        candidates.append((score, str(col)))
    if not candidates:
        return None
    return sorted(candidates, reverse=True)[0][1]


def _parse_risk_level(value: object) -> str | None:
    if value is None:
        return None

    text = str(value).strip().lower()
    if not text:
        return None

    if any(token in text for token in ["low", "conservative", "safe"]):
        return "Low"
    if any(token in text for token in ["medium", "moderate", "balanced"]):
        return "Medium"
    if any(token in text for token in ["high", "aggressive", "volatile"]):
        return "High"

    number = _parse_numeric(value)
    if number is None:
        return None

    if 0 <= number <= 1:
        number *= 100

    if number <= 33:
        return "Low"
    if number <= 66:
        return "Medium"
    return "High"


def _standardize_investment_details(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    issues: list[str] = []
    if raw_df.empty:
        return pd.DataFrame(columns=["investment_type", "amount_invested", "returns_ratio", "risk_level"]), [
            "Investment file is empty.",
        ]

    frame = raw_df.copy()
    frame.columns = [str(col) for col in frame.columns]
    columns = [str(col) for col in frame.columns]

    type_col = _infer_column(columns, _TYPE_ALIASES) or _infer_text_column(frame)
    amount_col = _infer_column(columns, _AMOUNT_ALIASES)
    current_col = _infer_column(columns, _CURRENT_VALUE_ALIASES)
    return_col = _infer_column(columns, _RETURN_ALIASES)
    risk_col = _infer_column(columns, _RISK_ALIASES)

    if type_col is None:
        frame["investment_type"] = "Unknown"
        issues.append("Investment type column was not found; using Unknown type.")
    else:
        frame["investment_type"] = frame[type_col].fillna("Unknown").astype(str)

    if amount_col is None:
        numeric_candidates = [col for col in frame.columns if pd.api.types.is_numeric_dtype(frame[col])]
        if numeric_candidates:
            amount_col = numeric_candidates[0]
            issues.append("Investment amount column inferred from numeric data.")
        else:
            frame["amount_invested"] = 0.0
            issues.append("Investment amount is missing; metrics may be conservative.")

    if amount_col is not None:
        frame["amount_invested"] = frame[amount_col].apply(_parse_numeric)

    frame["amount_invested"] = frame["amount_invested"].fillna(0.0).astype(float).abs()

    returns_ratio = pd.Series([None] * len(frame), index=frame.index, dtype="object")
    if return_col is not None:
        parsed_returns = frame[return_col].apply(_parse_numeric)
        norm_name = _normalize_col(return_col)
        if any(token in norm_name for token in ["pct", "percent", "roi", "xirr"]):
            returns_ratio = parsed_returns.apply(lambda x: None if x is None else (x / 100.0 if abs(x) > 1 else x))
        else:
            if (frame["amount_invested"] > 0).any():
                returns_ratio = parsed_returns / frame["amount_invested"].replace({0.0: pd.NA})
            else:
                returns_ratio = parsed_returns
    elif current_col is not None:
        current_val = frame[current_col].apply(_parse_numeric)
        returns_ratio = (current_val - frame["amount_invested"]) / frame["amount_invested"].replace({0.0: pd.NA})
    else:
        issues.append("Returns are unavailable in investment file.")

    frame["returns_ratio"] = pd.to_numeric(returns_ratio, errors="coerce")

    if risk_col is not None:
        frame["risk_level"] = frame[risk_col].apply(_parse_risk_level)
    else:
        frame["risk_level"] = None
        issues.append("Risk level is unavailable in investment file.")

    standardized = frame[["investment_type", "amount_invested", "returns_ratio", "risk_level"]].copy()
    standardized = standardized[standardized["amount_invested"] > 0]

    if standardized.empty:
        issues.append("No valid invested amount rows found in investment file.")

    return standardized, issues[:3]


def _monthly_features(clean_df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    frame = clean_df.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"])
    frame["month"] = frame["date"].dt.to_period("M").astype(str)

    monthly_income = frame.groupby("month")["amount"].apply(lambda s: s[s > 0].sum()).sort_index()
    monthly_expense = frame.groupby("month")["amount"].apply(lambda s: s[s < 0].abs().sum()).sort_index()
    monthly_net = monthly_income - monthly_expense
    return monthly_income, monthly_expense, monthly_net


def _payment_consistency(clean_df: pd.DataFrame) -> float:
    frame = clean_df.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"])
    if frame.empty:
        return 0.5

    frame["month"] = frame["date"].dt.to_period("M").astype(str)
    total_months = max(frame["month"].nunique(), 1)

    desc = frame["description"].fillna("").astype(str).str.lower()
    category = frame.get("category", pd.Series(["Other"] * len(frame))).astype(str)
    obligation_mask = (category.isin(["EMI", "Rent"])) | desc.str.contains("emi|loan|rent")
    obligation_df = frame.loc[obligation_mask & (frame["amount"] < 0)].copy()

    if obligation_df.empty:
        return 0.65

    monthly_obligation = obligation_df.groupby("month")["amount"].apply(lambda s: s.abs().sum())
    active_ratio = float(monthly_obligation.index.nunique()) / float(total_months)
    avg = float(monthly_obligation.mean()) if not monthly_obligation.empty else 0.0
    std = float(monthly_obligation.std(ddof=0)) if not monthly_obligation.empty else 0.0
    variation = std / avg if avg > 0 else 0.0

    score = (0.6 * active_ratio) + (0.4 * (1.0 - _clamp(variation, 0.0, 1.0)))
    return _clamp(score, 0.0, 1.0)


def _spending_stability(monthly_expense: pd.Series) -> float:
    if monthly_expense.empty or len(monthly_expense) < 2:
        return 0.65
    avg = float(monthly_expense.mean())
    std = float(monthly_expense.std(ddof=0))
    cv = std / avg if avg > 0 else 1.0
    return _clamp(1.0 - (cv / 0.8), 0.0, 1.0)


def _credit_reasons(
    debt_ratio: float,
    savings_rate: float,
    payment_consistency: float,
    spending_stability: float,
    risk_score: float,
) -> list[str]:
    reasons: list[str] = []

    if debt_ratio >= 0.45:
        reasons.append("Debt-to-income ratio is high, which lowers credit strength.")
    elif debt_ratio <= 0.25:
        reasons.append("Debt-to-income ratio is controlled, supporting a stronger score.")

    if savings_rate < 0.12:
        reasons.append("Savings rate is low, reducing repayment buffer capacity.")
    elif savings_rate >= 0.25:
        reasons.append("Savings behavior is strong and improves financial resilience.")

    if payment_consistency < 0.65:
        reasons.append("Recurring obligation payments appear inconsistent month to month.")
    elif payment_consistency > 0.9:
        reasons.append("Recurring obligations appear consistently serviced across months.")

    if spending_stability < 0.5:
        reasons.append("Spending volatility is elevated and weakens score confidence.")

    if risk_score > 60:
        reasons.append("High financial risk score negatively impacts credit outlook.")
    elif risk_score < 35:
        reasons.append("Lower overall risk score supports credit quality.")

    if len(reasons) < 2:
        reasons.append("Transaction behavior is moderate with no severe stress indicators.")
    if len(reasons) < 2:
        reasons.append("Improved consistency in savings and obligations can raise the score.")

    return reasons[:3]


def _detect_investment_type(description: str) -> str | None:
    text = description.lower()
    for inv_type, keywords in _INVESTMENT_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return inv_type
    return None


def _investment_analysis(
    clean_df: pd.DataFrame,
    monthly_income: pd.Series,
    risk_score: float,
    investment_file_path: Path | None = None,
) -> tuple[dict[str, Any], list[str]]:
    explicit_investment_df: pd.DataFrame | None = None
    explicit_issues: list[str] = []
    if investment_file_path is not None and Path(investment_file_path).exists():
        try:
            loaded_df = _load_investment_file(Path(investment_file_path))
            explicit_investment_df, explicit_issues = _standardize_investment_details(loaded_df)
        except Exception as exc:
            explicit_issues = [f"Could not parse investment details file: {exc}"]

    frame = clean_df.copy()
    frame["description"] = frame["description"].fillna("").astype(str)
    frame["investment_type"] = frame["description"].apply(_detect_investment_type)
    tx_invest_df = frame[frame["investment_type"].notna()].copy()

    user_profile = _risk_profile(risk_score)
    recommendations: list[str] = []

    if explicit_investment_df is not None and not explicit_investment_df.empty:
        inv_df = explicit_investment_df.copy()

        invested = float(inv_df["amount_invested"].sum())
        avg_monthly_income = float(monthly_income.mean()) if not monthly_income.empty else 0.0
        invest_to_income = (invested / max(avg_monthly_income * max(len(monthly_income), 1), 1.0)) if avg_monthly_income > 0 else 0.0

        type_totals = inv_df.groupby("investment_type", as_index=False)["amount_invested"].sum().sort_values("amount_invested", ascending=False)
        diversification = int((type_totals["amount_invested"] > 0).sum())
        dominant_type = str(type_totals.iloc[0]["investment_type"]) if not type_totals.empty else "Unknown"

        return_series = inv_df["returns_ratio"].dropna().astype(float)
        avg_return = float(return_series.mean()) if not return_series.empty else None

        risk_map = {"Low": 0.25, "Medium": 0.55, "High": 0.85}
        profile_target = {"low": 0.30, "medium": 0.55, "high": 0.80}[user_profile]
        observed_risk_series = inv_df["risk_level"].map(risk_map).dropna()
        observed_risk = float(observed_risk_series.mean()) if not observed_risk_series.empty else profile_target
        risk_gap = abs(observed_risk - profile_target)

        quality = 50.0
        issues = list(explicit_issues)

        if diversification >= 3:
            quality += 15
        elif diversification == 2:
            quality += 8
        else:
            quality -= 10
            issues.append("Portfolio diversification is low and concentrated.")

        if avg_return is None:
            quality -= 8
            issues.append("Return data is incomplete, reducing confidence in investment quality.")
        elif avg_return > 0.12:
            quality += 18
        elif avg_return > 0.06:
            quality += 12
        elif avg_return > 0.02:
            quality += 6
        elif avg_return >= 0:
            quality += 2
        else:
            quality -= 12
            issues.append("Observed returns are weak or negative.")

        if risk_gap <= 0.15:
            quality += 12
        elif risk_gap <= 0.30:
            quality += 4
        else:
            quality -= 14
            issues.append("Investment risk is not aligned with your financial risk profile.")

        if invest_to_income > 0.50:
            quality -= 8
            issues.append("Investment allocation is high relative to income and may strain liquidity.")
        elif invest_to_income < 0.03:
            quality -= 4
            issues.append("Investment allocation is low versus your income capacity.")
        else:
            quality += 5

        quality = _clamp(quality, 0.0, 100.0)
        if quality >= 72:
            status = "Good"
        elif quality >= 48:
            status = "Moderate"
        else:
            status = "Poor"

        avg_return_text = "N/A" if avg_return is None else f"{avg_return * 100:.1f}%"
        summary = (
            f"Investment quality is {status.lower()} based on {diversification} active asset buckets, "
            f"average return {avg_return_text}, and risk alignment to your {user_profile}-risk profile."
        )

        if status == "Good":
            recommendations.append("Continue the current plan and rebalance quarterly to keep allocation aligned to targets.")
            recommendations.append("Optimize by adding one uncorrelated asset class to strengthen diversification further.")
        elif status == "Moderate":
            recommendations.append("Improve diversification across equity, debt, and safer instruments for better consistency.")
            if user_profile == "low":
                recommendations.append("Increase fixed deposits or low-volatility debt funds and reduce high-risk exposure.")
            elif user_profile == "medium":
                recommendations.append("Use index fund SIPs as core holdings and limit speculative positions.")
            else:
                recommendations.append("Maintain growth assets but cap high-volatility allocations with strict limits.")
        else:
            if user_profile == "low":
                recommendations.append("Shift core allocation to fixed deposits and high-quality debt mutual funds immediately.")
            elif user_profile == "medium":
                recommendations.append("Move concentrated positions into diversified index funds and mutual fund SIPs.")
            else:
                recommendations.append("Retain selective growth holdings but reduce concentrated high-risk bets.")

            recommendations.append("Build emergency fund allocation before adding further market risk.")

        if not any("emergency" in rec.lower() for rec in recommendations):
            recommendations.append("Maintain an emergency fund allocation before scaling investment risk.")

        return {
            "status": status,
            "summary": summary,
            "issues": list(dict.fromkeys(issues))[:2],
        }, recommendations

    inv_df = tx_invest_df

    if inv_df.empty:
        status = "Moderate"
        summary = "No explicit investment transactions were detected in the provided data, so quality is assessed conservatively."
        issues = [
            "Investment details are limited or unavailable in transaction records.",
            "Returns cannot be validated without tagged investment inflow/outflow records.",
        ]

        if user_profile == "low":
            recommendations.append("Start with fixed deposits and a small debt or hybrid mutual fund SIP to build stable exposure.")
        elif user_profile == "medium":
            recommendations.append("Begin with index fund SIPs and keep a balanced allocation between equity and debt funds.")
        else:
            recommendations.append("Build a diversified core portfolio first, then cap high-risk assets to a defined limit.")

        recommendations.append("Create or maintain an emergency fund covering at least 4-6 months of essential expenses.")
        recommendations.append("Tag investment transactions separately (type, amount, returns) for sharper future analysis.")

        if explicit_issues:
            issues = (issues + explicit_issues)[:2]

        return {
            "status": status,
            "summary": summary,
            "issues": issues,
        }, recommendations

    inv_df["month"] = pd.to_datetime(inv_df["date"], errors="coerce").dt.to_period("M").astype(str)
    invested = inv_df["amount"].where(inv_df["amount"] < 0, 0.0).abs().sum()
    realized = inv_df["amount"].where(inv_df["amount"] > 0, 0.0).sum()
    return_ratio = (float(realized) / float(invested)) if invested > 0 else None

    per_type = (
        inv_df.assign(invested_amount=inv_df["amount"].where(inv_df["amount"] < 0, 0.0).abs())
        .groupby("investment_type", as_index=False)["invested_amount"]
        .sum()
    )
    per_type = per_type.sort_values("invested_amount", ascending=False)

    diversification = int((per_type["invested_amount"] > 0).sum())
    dominant_type = str(per_type.iloc[0]["investment_type"]) if not per_type.empty else "Unknown"
    dominant_risk = _TYPE_RISK.get(dominant_type, "Medium")

    avg_monthly_income = float(monthly_income.mean()) if not monthly_income.empty else 0.0
    avg_monthly_invest = float(inv_df.groupby("month")["amount"].apply(lambda s: s[s < 0].abs().sum()).mean()) if not inv_df.empty else 0.0
    invest_to_income = (avg_monthly_invest / avg_monthly_income) if avg_monthly_income > 0 else 0.0

    quality = 50.0
    issues: list[str] = []

    if diversification >= 2:
        quality += 12
    else:
        quality -= 10
        issues.append("Investment allocation is concentrated in too few instruments.")

    if return_ratio is None:
        quality -= 5
        issues.append("Return records are not explicitly available for investment transactions.")
    elif return_ratio > 0.08:
        quality += 15
    elif return_ratio >= 0.03:
        quality += 8
    elif return_ratio >= 0:
        quality += 2
    else:
        quality -= 12
        issues.append("Observed investment cashflows indicate weak or negative realized returns.")

    if user_profile == "low":
        if dominant_risk == "High":
            quality -= 20
            issues.append("Current investment risk appears high for a low-risk financial profile.")
        elif dominant_risk == "Medium":
            quality += 4
        else:
            quality += 10
    elif user_profile == "medium":
        if dominant_risk == "High" and diversification < 2:
            quality -= 10
            issues.append("High-risk concentration is elevated for a medium-risk profile.")
        else:
            quality += 6
    else:
        if dominant_risk == "High":
            quality += 8
        else:
            quality += 4

    if invest_to_income > 0.4:
        quality -= 8
        issues.append("Monthly investment allocation is high relative to income and may reduce liquidity.")
    elif invest_to_income < 0.05:
        quality -= 4
        issues.append("Investment allocation is low relative to monthly income potential.")
    else:
        quality += 6

    quality = _clamp(quality, 0.0, 100.0)
    if quality >= 70:
        status = "Good"
    elif quality >= 45:
        status = "Moderate"
    else:
        status = "Poor"

    summary = (
        f"Investment mix is {status.lower()} with dominant exposure in {dominant_type}. "
        f"Diversification count is {diversification} and risk alignment to profile is {user_profile}."
    )

    if status == "Good":
        recommendations.append("Continue current investment approach but rebalance quarterly to preserve risk alignment.")
        recommendations.append("Increase diversification by adding one complementary asset class to reduce concentration risk.")
    elif status == "Moderate":
        recommendations.append("Improve diversification across at least two asset classes to stabilize return variability.")
        if user_profile == "low":
            recommendations.append("Shift part of high-volatility holdings toward fixed deposits or debt-oriented funds.")
        elif user_profile == "medium":
            recommendations.append("Anchor portfolio with index fund SIPs and reduce speculative exposure.")
        else:
            recommendations.append("Keep growth assets, but cap speculative allocation with strict limits and periodic profit booking.")
    else:
        if user_profile == "low":
            recommendations.append("Move core allocation to fixed deposits and low-volatility mutual funds before taking additional risk.")
        elif user_profile == "medium":
            recommendations.append("Rebuild portfolio using index funds and diversified SIPs instead of concentrated bets.")
        else:
            recommendations.append("Retain growth assets selectively and reduce concentrated high-risk positions to improve consistency.")
        recommendations.append("Reallocate a portion of investments to emergency reserves to improve short-term resilience.")

    if not any("emergency" in item.lower() for item in recommendations):
        recommendations.append("Maintain an emergency fund allocation before increasing high-risk investment exposure.")

    if len(issues) < 2:
        issues.append("Investment performance tracking can be improved with explicit return tagging.")

    return {
        "status": status,
        "summary": summary,
        "issues": issues[:2],
    }, recommendations


def _final_recommendations(
    base_recommendations: list[str],
    debt_ratio: float,
    savings_rate: float,
    investment_status: str,
    profile: str,
) -> list[str]:
    recs = list(dict.fromkeys(base_recommendations))

    if debt_ratio > 0.4:
        recs.append("Reduce high-interest debt first; prioritize EMI burden reduction before increasing risk assets.")

    if savings_rate < 0.2:
        recs.append("Set an automated savings transfer to increase monthly savings rate toward at least 20%.")

    if investment_status == "Good" and profile in {"medium", "high"}:
        recs.append("Use periodic rebalancing and a fixed asset-allocation policy to sustain long-term investment quality.")

    while len(recs) < 3:
        recs.append("Review budget, debt, and portfolio allocation monthly and track drift against your risk profile.")

    return recs[:3]


def run(
    clean_data_path: Path = CLEAN_DATA_FILE,
    risk_score_path: Path = RISK_SCORE_FILE,
    forecast_path: Path = FORECAST_FILE,
    investment_file_path: Path | None = None,
    output_path: Path = FINANCIAL_INTELLIGENCE_FILE,
) -> Path:
    ensure_output_dirs()

    clean_df = pd.read_parquet(clean_data_path)
    risk_score_payload = read_json(risk_score_path)
    _ = read_json(forecast_path)

    monthly_income, monthly_expense, monthly_net = _monthly_features(clean_df)
    total_income = float(monthly_income.sum()) if not monthly_income.empty else 0.0
    total_net = float(monthly_net.sum()) if not monthly_net.empty else 0.0

    debt_ratio = float(risk_score_payload.get("debt_ratio", 0.0) or 0.0)
    savings_rate = float(risk_score_payload.get("savings_rate", 0.0) or (total_net / total_income if total_income > 0 else 0.0))
    risk_score = float(risk_score_payload.get("score", 50.0) or 50.0)

    payment_consistency = _payment_consistency(clean_df)
    spending_stability = _spending_stability(monthly_expense)
    debt_health = 1.0 - _clamp(debt_ratio, 0.0, 1.0)
    savings_behavior = _clamp((savings_rate + 0.05) / 0.35, 0.0, 1.0)
    risk_inverse = 1.0 - _clamp(risk_score / 100.0, 0.0, 1.0)

    credit_quality = (
        payment_consistency * 0.24
        + debt_health * 0.24
        + savings_behavior * 0.20
        + spending_stability * 0.16
        + risk_inverse * 0.16
    )
    credit_raw = int(round(300 + (550 * _clamp(credit_quality, 0.0, 1.0))))
    credit_score = int(_clamp(float(credit_raw), 300.0, 850.0))
    credit_category = _credit_category(credit_score)

    reasons = _credit_reasons(
        debt_ratio=debt_ratio,
        savings_rate=savings_rate,
        payment_consistency=payment_consistency,
        spending_stability=spending_stability,
        risk_score=risk_score,
    )

    investment_analysis, investment_recs = _investment_analysis(
        clean_df=clean_df,
        monthly_income=monthly_income,
        risk_score=risk_score,
        investment_file_path=investment_file_path,
    )

    recommendations = _final_recommendations(
        base_recommendations=investment_recs,
        debt_ratio=debt_ratio,
        savings_rate=savings_rate,
        investment_status=str(investment_analysis["status"]),
        profile=_risk_profile(risk_score),
    )

    payload = {
        "credit_score": {
            "score": int(credit_score),
            "category": credit_category,
            "reasons": reasons[:3],
        },
        "investment_analysis": {
            "status": str(investment_analysis["status"]),
            "summary": str(investment_analysis["summary"]),
            "issues": list(investment_analysis["issues"])[:2],
        },
        "recommendations": recommendations[:3],
    }

    write_json(output_path, payload)
    return output_path
