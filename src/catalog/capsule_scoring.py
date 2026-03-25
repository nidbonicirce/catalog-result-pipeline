from __future__ import annotations

from collections import Counter

from src.catalog.scoring import FX_TO_RUB


CORE_ROLES = ("top", "bottom", "shoes", "outerwear")


def normalize_capsule_metrics(
    *,
    looks: list[dict],
    shortlist: dict[str, list[dict]],
    item_map: dict[str, dict],
    budget: float | None = None,
    currency: str | None = None,
) -> dict:
    # reuseRatio = repeated occupied look-slots / all occupied look-slots.
    # Example: 3 looks x 4 slots = 12 slots, 7 unique items -> 5 repeated slots -> 0.4167.
    look_count = len(looks)
    unique_items = {item_id for look in looks for item_id in look.get("items", [])}
    total_items = len(unique_items)
    total_slots = sum(len(look.get("items", [])) for look in looks)
    repeated_slots = total_slots - total_items
    reuse_ratio = round(repeated_slots / total_slots, 4) if total_slots else 0.0

    role_counts = {role: 0 for role in CORE_ROLES}
    for look in looks:
        for role in look.get("roles", {}):
            if role in role_counts:
                role_counts[role] += 1

    core_role_coverage = {
        role: int(any(role in look.get("roles", {}) for look in looks))
        for role in CORE_ROLES
    }

    shoes_available = len(shortlist.get("shoes", [])) > 0
    shoes_missing_count = sum(1 for look in looks if "shoes" not in look.get("roles", {})) if shoes_available else 0

    overlap_ratios: list[float] = []
    seen_pairs: Counter[tuple[str, str]] = Counter()
    silhouette_counts: Counter[tuple[str, ...]] = Counter()
    for index, look in enumerate(looks):
        roles = look.get("roles", {})
        top_bottom = tuple(sorted((str(roles.get("top", "")), str(roles.get("bottom", "")))))
        if all(top_bottom):
            seen_pairs[top_bottom] += 1
        silhouette = tuple(role for role in ("top", "bottom", "shoes", "outerwear") if role in roles)
        silhouette_counts[silhouette] += 1

        items_a = set(look.get("items", []))
        for other in looks[index + 1:]:
            items_b = set(other.get("items", []))
            union = items_a | items_b
            overlap_ratios.append(len(items_a & items_b) / len(union) if union else 0.0)

    duplicate_look_penalty = round(
        sum(max(count - 1, 0) * 0.18 for count in seen_pairs.values()) + sum(max(count - 1, 0) * 0.08 for count in silhouette_counts.values()),
        4,
    )
    overreuse_penalty = round(max(0.0, reuse_ratio - 0.62) * 0.9, 4)
    average_overlap = round(sum(overlap_ratios) / len(overlap_ratios), 4) if overlap_ratios else 0.0
    look_diversity = round(max(0.0, 1.0 - average_overlap - duplicate_look_penalty), 4)
    capsule_compactness = round(max(0.0, 1.0 - abs(total_items - 8) / 8), 4) if total_items else 0.0

    total_price = round(sum(float(item_map[item_id].get("price") or 0.0) for item_id in unique_items), 2)
    normalized_budget = None
    if budget is not None and budget > 0:
        normalized_budget = budget * FX_TO_RUB.get((currency or "RUB").upper(), 1.0)
    budget_fit = normalized_budget is None or total_price <= normalized_budget
    if normalized_budget is None or normalized_budget <= 0:
        budget_score = 0.72
    else:
        gap = abs(total_price - normalized_budget) / normalized_budget
        budget_score = max(0.0, 1.0 - gap * 1.2)
        if total_price > normalized_budget:
            budget_score = max(0.0, budget_score - 0.2)
        budget_score = round(budget_score, 4)

    role_coverage_score = round(
        (
            0.3 * core_role_coverage["top"]
            + 0.3 * core_role_coverage["bottom"]
            + 0.25 * (1.0 if (not shoes_available or core_role_coverage["shoes"]) else 0.0)
            + 0.15 * core_role_coverage["outerwear"]
        ),
        4,
    )

    structurally_valid = (
        2 <= look_count <= 4
        and 4 <= total_items <= 12
        and all({"top", "bottom"}.issubset(set(look.get("roles", {}).keys())) for look in looks)
        and (not shoes_available or shoes_missing_count == 0)
        and budget_fit
        and all(overlap <= 0.75 for overlap in overlap_ratios)
        and look_diversity >= 0.18
    )

    return {
        "lookCount": look_count,
        "totalItems": total_items,
        "totalSlots": total_slots,
        "repeatedSlotCount": repeated_slots,
        "reuseRatio": reuse_ratio,
        "budgetFit": budget_fit,
        "budgetUsed": total_price,
        "lookDiversity": look_diversity,
        "averageLookOverlap": average_overlap,
        "capsuleCompactness": capsule_compactness,
        "roleCoverageScore": role_coverage_score,
        "budgetScore": budget_score,
        "overreusePenalty": overreuse_penalty,
        "duplicateLookPenalty": duplicate_look_penalty,
        "structurallyValid": structurally_valid,
        "coreRoleCoverage": core_role_coverage,
        "shoesMissingCount": shoes_missing_count,
    }


def score_capsule(
    *,
    looks: list[dict],
    shortlist: dict[str, list[dict]],
    item_map: dict[str, dict],
    budget: float | None = None,
    currency: str | None = None,
) -> tuple[dict, float]:
    metrics = normalize_capsule_metrics(
        looks=looks,
        shortlist=shortlist,
        item_map=item_map,
        budget=budget,
        currency=currency,
    )
    average_look_score = round(
        sum(float(look.get("lookScore") or 0.0) for look in looks) / len(looks),
        4,
    ) if looks else 0.0
    reuse_score = round(min(1.0, metrics["reuseRatio"] / 0.45), 4) if looks else 0.0
    diversity_score = metrics["lookDiversity"]
    compactness_score = metrics["capsuleCompactness"]
    budget_score = metrics["budgetScore"]
    role_coverage_score = metrics["roleCoverageScore"]

    capsule_score = max(
        0.0,
        min(
            1.0,
            average_look_score * 0.28
            + reuse_score * 0.18
            + diversity_score * 0.16
            + compactness_score * 0.12
            + budget_score * 0.14
            + role_coverage_score * 0.12
            - metrics["overreusePenalty"] * 0.18
            - metrics["duplicateLookPenalty"] * 0.12
            + (0.06 if metrics["structurallyValid"] else 0.0),
        ),
    )

    scored_metrics = {
        "averageLookScore": average_look_score,
        "reuseScore": reuse_score,
        "diversityScore": diversity_score,
        "compactnessScore": compactness_score,
        "budgetScore": budget_score,
        "roleCoverageScore": role_coverage_score,
        "overreusePenalty": metrics["overreusePenalty"],
        "duplicateLookPenalty": metrics["duplicateLookPenalty"],
        **metrics,
    }
    return scored_metrics, round(capsule_score, 4)
