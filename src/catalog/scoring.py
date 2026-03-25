from __future__ import annotations

from collections import Counter


ROLE_UTILITY = {
    "top": 0.92,
    "bottom": 0.96,
    "shoes": 0.88,
    "outerwear": 0.74,
    "accessory": 0.52,
    "other": 0.4,
}

FX_TO_RUB = {
    "RUB": 1.0,
    "USD": 92.0,
    "EUR": 100.0,
}


def classify_price_bucket(price: float) -> str:
    if price <= 2500:
        return "low"
    if price <= 6000:
        return "mid"
    return "high"


def classify_archetype(row: dict) -> str:
    title = str(row.get("title") or "").lower()
    role = str(row.get("normalizedRole") or "other")
    price = float(row.get("price") or 0.0)
    price_bucket = classify_price_bucket(price)

    statement_keywords = ("sequins", "metallic", "animal", "leopard", "graphic", "bold", "print")
    supporting_keywords = ("cardigan", "overshirt", "jacket", "coat", "hoodie", "blazer")
    filler_keywords = ("sock", "cap", "belt", "scarf", "glove", "beanie")

    if role in {"bottom", "shoes"} and price_bucket in {"mid", "high"}:
        return "anchor"
    if role == "top" and any(keyword in title for keyword in ("shirt", "tee", "t-shirt", "sweater", "polo")):
        return "anchor"
    if any(keyword in title for keyword in statement_keywords):
        return "statement"
    if role == "accessory" or any(keyword in title for keyword in filler_keywords):
        return "filler"
    if role == "outerwear" or any(keyword in title for keyword in supporting_keywords):
        return "supporting"
    return "supporting"


def compute_candidate_scores(
    rows: list[dict],
    *,
    budget: float | None = None,
    budget_currency: str | None = None,
) -> list[dict]:
    if not rows:
        return []

    brand_counts = Counter(str(row.get("brand") or "") for row in rows if row.get("brand"))
    title_counts = Counter(str(row.get("title") or "") for row in rows if row.get("title"))
    max_score = max(float(row.get("score") or 0.0) for row in rows) or 1.0

    scored_rows: list[dict] = []
    for row in rows:
        base_score = float(row.get("score") or 0.0)
        role = str(row.get("normalizedRole") or "other")
        archetype = classify_archetype(row)
        price = float(row.get("price") or 0.0)

        relevance_score = base_score / max_score

        title = str(row.get("title") or "").lower()
        brand = str(row.get("brand") or "")
        versatile_bonus = 0.0
        if any(keyword in title for keyword in ("black", "white", "grey", "gray", "navy", "beige", "brown")):
            versatile_bonus += 0.12
        if archetype == "anchor":
            versatile_bonus += 0.14
        if role in {"top", "bottom", "shoes"}:
            versatile_bonus += 0.1
        if role == "accessory":
            versatile_bonus -= 0.08
        versatility_score = max(0.0, min(1.0, 0.55 + versatile_bonus))

        role_utility_score = ROLE_UTILITY.get(role, ROLE_UTILITY["other"])

        normalized_budget = None
        if budget is not None and budget > 0:
            normalized_budget = budget * FX_TO_RUB.get((budget_currency or "RUB").upper(), 1.0)

        if normalized_budget is None or normalized_budget <= 0:
            price_fit_score = 0.7
        else:
            target_item_price = max(1200.0, normalized_budget / 8.0)
            relative_gap = abs(price - target_item_price) / max(target_item_price, 1.0)
            price_fit_score = max(0.0, 1.0 - relative_gap * 0.55)
            if archetype == "anchor" and price <= normalized_budget * 0.25:
                price_fit_score = min(1.0, price_fit_score + 0.08)
            if price > normalized_budget * 0.35:
                price_fit_score = max(0.0, price_fit_score - 0.22)

        duplication_penalty = min(
            0.35,
            max(brand_counts.get(brand, 0) - 1, 0) * 0.03
            + max(title_counts.get(str(row.get("title") or ""), 0) - 1, 0) * 0.08,
        )

        capsule_fit_score = max(
            0.0,
            min(
                1.0,
                relevance_score * 0.34
                + versatility_score * 0.22
                + role_utility_score * 0.18
                + price_fit_score * 0.18
                + (0.12 if archetype in {"anchor", "supporting"} else 0.05 if archetype == "statement" else 0.02)
                - duplication_penalty,
            ),
        )

        scored_rows.append(
            {
                **row,
                "archetype": archetype,
                "relevanceScore": round(relevance_score, 4),
                "versatilityScore": round(versatility_score, 4),
                "roleUtilityScore": round(role_utility_score, 4),
                "priceFitScore": round(price_fit_score, 4),
                "duplicationPenalty": round(duplication_penalty, 4),
                "capsuleFitScore": round(capsule_fit_score, 4),
            }
        )

    return sorted(scored_rows, key=lambda row: float(row["capsuleFitScore"]), reverse=True)
