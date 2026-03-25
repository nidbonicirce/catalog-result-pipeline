from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

from src.catalog.scoring import FX_TO_RUB


CORE_ROLES = {"top", "bottom", "shoes", "outerwear"}
PAIR_ROLE_SCORES: dict[tuple[str, str], float] = {
    ("top", "bottom"): 1.0,
    ("bottom", "top"): 1.0,
    ("top", "outerwear"): 0.94,
    ("outerwear", "top"): 0.94,
    ("top", "shoes"): 0.72,
    ("shoes", "top"): 0.72,
    ("bottom", "shoes"): 0.96,
    ("shoes", "bottom"): 0.96,
    ("outerwear", "bottom"): 0.82,
    ("bottom", "outerwear"): 0.82,
}

STYLE_FAMILIES: dict[str, tuple[str, ...]] = {
    "smart": ("tailored", "blazer", "shirt", "loafer", "smart", "office", "formal", "trouser", "coat"),
    "casual": ("casual", "tee", "t-shirt", "jean", "denim", "sneaker", "hoodie", "jogger", "overshirt"),
    "sport": ("sport", "trainer", "running", "track", "athletic", "jersey"),
    "minimal": ("minimal", "clean", "neutral", "plain", "basic", "beige", "black", "white", "grey", "gray", "navy"),
    "statement": ("graphic", "metallic", "animal", "leopard", "sequins", "bold", "print", "logo"),
    "utility": ("cargo", "bomber", "parka", "puffer", "workwear", "utility", "field"),
}

REUSE_BONUS_BY_ROLE = {
    "top": 0.12,
    "bottom": 0.14,
    "shoes": 0.1,
    "outerwear": 0.08,
    "accessory": 0.03,
    "other": 0.0,
}


def _pair_type(role_a: str, role_b: str) -> str | None:
    if {role_a, role_b} == {"top", "bottom"}:
        return "top-bottom"
    if {role_a, role_b} == {"top", "outerwear"}:
        return "top-outerwear"
    if {role_a, role_b} == {"top", "shoes"}:
        return "top-shoes"
    if {role_a, role_b} == {"bottom", "shoes"}:
        return "bottom-shoes"
    if {role_a, role_b} == {"outerwear", "bottom"}:
        return "outerwear-bottom"
    if "accessory" in {role_a, role_b} and ({role_a, role_b} & CORE_ROLES):
        return "accessory-core"
    return None


def _style_families(row: dict) -> set[str]:
    text = " ".join(
        [
            str(row.get("title") or "").lower(),
            str(row.get("category") or "").lower(),
            str(row.get("brand") or "").lower(),
        ]
    )
    families: set[str] = set()
    for family, keywords in STYLE_FAMILIES.items():
        if any(keyword in text for keyword in keywords):
            families.add(family)
    if not families:
        families.add("generic")
    return families


def _style_compatibility(row_a: dict, row_b: dict) -> float:
    families_a = _style_families(row_a)
    families_b = _style_families(row_b)
    shared = families_a & families_b

    score = 0.52
    if shared:
        score += 0.28
    if "minimal" in families_a or "minimal" in families_b:
        score += 0.08
    if "statement" in families_a and "statement" in families_b:
        score -= 0.2
    if "smart" in families_a and "sport" in families_b:
        score -= 0.12
    if "sport" in families_a and "smart" in families_b:
        score -= 0.12

    return max(0.0, min(1.0, score))


def _archetype_compatibility(row_a: dict, row_b: dict) -> float:
    left = str(row_a.get("archetype") or "supporting")
    right = str(row_b.get("archetype") or "supporting")
    pair = {left, right}

    if pair == {"anchor"}:
        return 0.88
    if pair == {"supporting"}:
        return 0.8
    if pair == {"anchor", "supporting"}:
        return 1.0
    if pair == {"statement"}:
        return 0.35
    if pair == {"anchor", "statement"}:
        return 0.7
    if pair == {"supporting", "statement"}:
        return 0.64
    if pair == {"filler", "anchor"}:
        return 0.58
    if pair == {"filler", "supporting"}:
        return 0.6
    if pair == {"filler", "statement"}:
        return 0.42
    return 0.56


def _price_harmony(row_a: dict, row_b: dict, budget: float | None, currency: str | None) -> float:
    price_a = float(row_a.get("price") or 0.0)
    price_b = float(row_b.get("price") or 0.0)
    if price_a <= 0 or price_b <= 0:
        return 0.62

    higher = max(price_a, price_b)
    lower = max(min(price_a, price_b), 1.0)
    ratio_penalty = min(0.35, ((higher / lower) - 1.0) * 0.12)

    score = 0.84 - ratio_penalty
    if budget and budget > 0:
        normalized_budget = budget * FX_TO_RUB.get((currency or "RUB").upper(), 1.0)
        target_pair_budget = max(2800.0, normalized_budget / 3.0)
        total_price = price_a + price_b
        gap = abs(total_price - target_pair_budget) / target_pair_budget
        score = score - min(0.28, gap * 0.32)
        if total_price > normalized_budget * 0.5:
            score -= 0.18

    return max(0.0, min(1.0, score))


def _duplication_conflict(row_a: dict, row_b: dict) -> float:
    penalty = 0.0
    title_a = str(row_a.get("title") or "").lower()
    title_b = str(row_b.get("title") or "").lower()
    category_a = str(row_a.get("category") or "").lower()
    category_b = str(row_b.get("category") or "").lower()
    brand_a = str(row_a.get("brand") or "").lower()
    brand_b = str(row_b.get("brand") or "").lower()

    if row_a.get("normalizedRole") == row_b.get("normalizedRole"):
        penalty += 0.16
    if category_a and category_a == category_b:
        penalty += 0.1
    if brand_a and brand_b and brand_a == brand_b:
        penalty += 0.04

    overlapping_tokens = {
        token
        for token in title_a.split()
        if len(token) > 3 and token in title_b.split()
    }
    penalty += min(0.18, len(overlapping_tokens) * 0.04)

    return min(0.42, penalty)


def _reuse_potential(row_a: dict, row_b: dict, pair_type: str) -> float:
    versatility = (float(row_a.get("versatilityScore") or 0.0) + float(row_b.get("versatilityScore") or 0.0)) / 2.0
    role_bonus = REUSE_BONUS_BY_ROLE.get(str(row_a.get("normalizedRole") or "other"), 0.0) + REUSE_BONUS_BY_ROLE.get(
        str(row_b.get("normalizedRole") or "other"),
        0.0,
    )
    pair_bonus = 0.0
    if pair_type in {"top-bottom", "bottom-shoes"}:
        pair_bonus = 0.12
    elif pair_type in {"top-outerwear", "outerwear-bottom"}:
        pair_bonus = 0.08
    elif pair_type == "accessory-core":
        pair_bonus = 0.02
    return max(0.0, min(1.0, versatility * 0.72 + role_bonus + pair_bonus))


def score_item_pair(row_a: dict, row_b: dict, *, budget: float | None = None, currency: str | None = None) -> dict | None:
    role_a = str(row_a.get("normalizedRole") or "other")
    role_b = str(row_b.get("normalizedRole") or "other")
    pair_type = _pair_type(role_a, role_b)
    if pair_type is None:
        return None

    role_score = PAIR_ROLE_SCORES.get((role_a, role_b), PAIR_ROLE_SCORES.get((role_b, role_a), 0.55))
    style_score = _style_compatibility(row_a, row_b)
    archetype_score = _archetype_compatibility(row_a, row_b)
    price_score = _price_harmony(row_a, row_b, budget, currency)
    duplication_penalty = _duplication_conflict(row_a, row_b)
    reuse_score = _reuse_potential(row_a, row_b, pair_type)

    pair_score = max(
        0.0,
        min(
            1.0,
            role_score * 0.24
            + style_score * 0.2
            + archetype_score * 0.16
            + price_score * 0.14
            + reuse_score * 0.2
            + ((float(row_a.get("capsuleFitScore") or 0.0) + float(row_b.get("capsuleFitScore") or 0.0)) / 2.0) * 0.12
            - duplication_penalty,
        ),
    )

    return {
        "itemAId": row_a["itemId"],
        "itemBId": row_b["itemId"],
        "pairType": pair_type,
        "roleCompatibilityScore": round(role_score, 4),
        "styleCompatibilityScore": round(style_score, 4),
        "archetypeCompatibilityScore": round(archetype_score, 4),
        "priceHarmonyScore": round(price_score, 4),
        "duplicationConflictPenalty": round(duplication_penalty, 4),
        "reusePotentialScore": round(reuse_score, 4),
        "pairCompatibilityScore": round(pair_score, 4),
    }


def _detect_reusable_core(items: list[dict], edges: list[dict]) -> dict:
    edge_counts: Counter[str] = Counter()
    weighted_scores: defaultdict[str, float] = defaultdict(float)

    for edge in edges:
        item_a = str(edge["itemAId"])
        item_b = str(edge["itemBId"])
        score = float(edge["pairCompatibilityScore"])
        edge_counts[item_a] += 1
        edge_counts[item_b] += 1
        weighted_scores[item_a] += score
        weighted_scores[item_b] += score

    reusable_items = []
    labels: list[str] = []
    item_map = {str(item["itemId"]): item for item in items}
    for item_id, item in item_map.items():
        degree = edge_counts.get(item_id, 0)
        if degree == 0:
            continue
        avg_score = weighted_scores[item_id] / degree
        role = str(item.get("normalizedRole") or "other")
        archetype = str(item.get("archetype") or "supporting")

        reusable_label = None
        if archetype == "anchor" and avg_score >= 0.72 and degree >= 2:
            reusable_label = "highCompatibilityAnchor"
        elif role == "bottom" and avg_score >= 0.68 and degree >= 2:
            reusable_label = "reusableBottom"
        elif role == "top" and avg_score >= 0.68 and degree >= 2:
            reusable_label = "reusableTop"
        elif role == "shoes" and avg_score >= 0.64 and degree >= 1:
            reusable_label = "reusableShoes"
        elif role == "outerwear" and avg_score >= 0.62 and degree >= 1:
            reusable_label = "supportiveOuterwear"

        if reusable_label is not None:
            labels.append(reusable_label)
            reusable_items.append(
                {
                    "itemId": item_id,
                    "title": item.get("title"),
                    "normalizedRole": role,
                    "archetype": archetype,
                    "label": reusable_label,
                    "compatibilityDegree": degree,
                    "averageCompatibilityScore": round(avg_score, 4),
                }
            )

    label_counts = Counter(item["label"] for item in reusable_items)
    return {
        "items": sorted(reusable_items, key=lambda item: (-item["averageCompatibilityScore"], -item["compatibilityDegree"])),
        "labelCounts": dict(label_counts),
        "labels": sorted(set(labels)),
    }


def build_compatibility_layer(
    items: list[dict],
    *,
    budget: float | None = None,
    currency: str | None = None,
    min_pair_score: float = 0.58,
    top_edges_per_item: int = 3,
) -> tuple[list[dict], dict, dict]:
    if not items:
        empty_summary = {
            "pairCount": 0,
            "strongPairCount": 0,
            "averagePairCompatibilityScore": 0.0,
            "pairTypeCounts": {},
            "pairTypeAverageScores": {},
            "pairBudgetPressure": {"highPressurePairShare": 0.0},
            "looksFeasible": False,
        }
        return [], empty_summary, {"items": [], "labelCounts": {}, "labels": []}

    raw_edges: list[dict] = []
    for row_a, row_b in combinations(items, 2):
        edge = score_item_pair(row_a, row_b, budget=budget, currency=currency)
        if edge is None:
            continue
        raw_edges.append(edge)

    raw_edges.sort(key=lambda edge: float(edge["pairCompatibilityScore"]), reverse=True)

    selected_edges: list[dict] = []
    per_item_counts: Counter[str] = Counter()
    for edge in raw_edges:
        score = float(edge["pairCompatibilityScore"])
        if score < min_pair_score:
            continue
        item_a = str(edge["itemAId"])
        item_b = str(edge["itemBId"])
        if per_item_counts[item_a] >= top_edges_per_item or per_item_counts[item_b] >= top_edges_per_item:
            continue
        selected_edges.append(edge)
        per_item_counts[item_a] += 1
        per_item_counts[item_b] += 1

    pair_type_counts = Counter(edge["pairType"] for edge in selected_edges)
    pair_type_average_scores = {
        pair_type: round(
            sum(float(edge["pairCompatibilityScore"]) for edge in selected_edges if edge["pairType"] == pair_type)
            / count,
            4,
        )
        for pair_type, count in pair_type_counts.items()
    }
    high_pressure_pairs = 0
    for edge in selected_edges:
        if float(edge["priceHarmonyScore"]) < 0.45:
            high_pressure_pairs += 1

    summary = {
        "pairCount": len(raw_edges),
        "strongPairCount": len(selected_edges),
        "averagePairCompatibilityScore": round(
            sum(float(edge["pairCompatibilityScore"]) for edge in selected_edges) / len(selected_edges),
            4,
        )
        if selected_edges
        else 0.0,
        "pairTypeCounts": dict(pair_type_counts),
        "pairTypeAverageScores": pair_type_average_scores,
        "pairBudgetPressure": {
            "highPressurePairShare": round(high_pressure_pairs / len(selected_edges), 4) if selected_edges else 0.0,
        },
        "looksFeasible": pair_type_counts.get("top-bottom", 0) >= 2 and pair_type_counts.get("bottom-shoes", 0) >= 1,
    }
    reusable_core = _detect_reusable_core(items, selected_edges)
    return selected_edges, summary, reusable_core
