import re

from finsight.config import CATEGORIES, CATEGORY_KEYWORDS


_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE = re.compile(r"\s+")


def normalize_description(text: str) -> str:
    cleaned = _NON_ALNUM.sub(" ", text.lower())
    return _MULTI_SPACE.sub(" ", cleaned).strip()


def assign_category(description: str) -> str:
    normalized = normalize_description(description)
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(keyword in normalized for keyword in keywords):
            return category
    if any(word in normalized for word in ["salary", "credited", "bonus", "income"]):
        return "Income"
    if "rent" in normalized:
        return "Rent"
    if "emi" in normalized or "loan" in normalized:
        return "EMI"
    return "Other"


def category_template_counts() -> dict[str, int]:
    return {category: 0 for category in CATEGORIES}
