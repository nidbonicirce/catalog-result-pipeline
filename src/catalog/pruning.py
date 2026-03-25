from __future__ import annotations

from collections import Counter, defaultdict


SHORTLIST_ROLE_TARGETS = {
    "top": (4, 6),
    "bottom": (3, 5),
    "shoes": (2, 4),
    "outerwear": (2, 4),
    "accessory": (0, 3),
    "other": (0, 1),
}

CORE_ROLES = ("top", "bottom", "shoes", "outerwear")


def _cluster_key(item: dict) -> str:
    title = str(item.get("title") or "").lower()
    tokens = [token for token in title.replace("-", " ").split() if len(token) > 3][:3]
    brand = str(item.get("brand") or "").lower()
    role = str(item.get("normalizedRole") or "other")
    category = str(item.get("category") or "").lower()
    return "|".join([role, brand, category, *tokens])


def _strong_edge_stats(edges: list[dict]) -> tuple[Counter[str], defaultdict[str, float]]:
    counts: Counter[str] = Counter()
    weighted: defaultdict[str, float] = defaultdict(float)
    for edge in edges:
        item_a = str(edge["itemAId"])
        item_b = str(edge["itemBId"])
        score = float(edge.get("pairCompatibilityScore") or 0.0)
        counts[item_a] += 1
        counts[item_b] += 1
        weighted[item_a] += score
        weighted[item_b] += score
    return counts, weighted


def _reusable_labels_map(reusable_core: dict | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not reusable_core:
        return mapping
    for item in reusable_core.get("items", []):
        mapping[str(item["itemId"])] = str(item["label"])
    return mapping


def _budget_contribution(item: dict) -> float:
    price_fit = float(item.get("priceFitScore") or 0.0)
    price = float(item.get("price") or 0.0)
    if price <= 0:
        return 0.58
    score = price_fit
    if price > 9000:
        score -= 0.12
    elif price < 1500:
        score -= 0.05
    return max(0.0, min(1.0, score))


def _role_coverage_contribution(role: str, role_counts: dict[str, int]) -> float:
    current = role_counts.get(role, 0)
    min_target, max_target = SHORTLIST_ROLE_TARGETS.get(role, (0, 1))
    if current < min_target:
        return 1.0
    if current < max_target:
        return 0.72
    return 0.34


def _shortlist_reason_tags(item: dict, *, strong_edges: int, reusable_label: str | None, role_counts: dict[str, int]) -> list[str]:
    tags: list[str] = []
    role = str(item.get("normalizedRole") or "other")
    if float(item.get("capsuleFitScore") or 0.0) >= 0.9:
        tags.append("high_capsule_fit")
    if strong_edges >= 2:
        tags.append("strong_pairing")
    if reusable_label is not None:
        tags.append(reusable_label)
    if _role_coverage_contribution(role, role_counts) >= 1.0:
        tags.append(f"fills_{role}")
    if float(item.get("priceFitScore") or 0.0) >= 0.82:
        tags.append("budget_fit")
    if not tags:
        tags.append("kept_for_variety")
    return tags[:4]


def _resolved_role_targets(role: str, available: int, total_available: int) -> tuple[int, int]:
    min_target, max_target = SHORTLIST_ROLE_TARGETS.get(role, (0, 1))
    compact_max = max_target
    if total_available <= 15:
        compact_max = {
            "top": 4,
            "bottom": 4,
            "shoes": 2,
            "outerwear": 3,
            "accessory": 2,
            "other": 0,
        }.get(role, max_target)
    elif total_available <= 20:
        compact_max = {
            "top": 5,
            "bottom": 4,
            "shoes": 3,
            "outerwear": 3,
            "accessory": 2,
            "other": 1,
        }.get(role, max_target)

    return min(min_target, available), min(compact_max, available)


def build_shortlist(
    pool: dict[str, list[dict]],
    compatibility_edges: list[dict],
    reusable_core: dict | None,
    *,
    budget: float | None = None,
    currency: str | None = None,
) -> tuple[dict[str, list[dict]], dict, dict]:
    del budget, currency

    role_counts_before = {role: len(items) for role, items in pool.items()}
    edge_counts, weighted_edge_scores = _strong_edge_stats(compatibility_edges)
    reusable_labels = _reusable_labels_map(reusable_core)
    shortlist: dict[str, list[dict]] = {role: [] for role in pool}
    role_counts_after: dict[str, int] = {role: 0 for role in pool}
    seen_clusters: set[str] = set()
    notes: list[str] = []

    all_items = [item for items in pool.values() for item in items]
    max_edge_count = max(edge_counts.values(), default=1)

    ranked_by_role: dict[str, list[dict]] = {}
    for role, items in pool.items():
        ranked_items: list[dict] = []
        for item in items:
            item_id = str(item["itemId"])
            strong_edges = edge_counts.get(item_id, 0)
            normalized_edge_score = strong_edges / max_edge_count if max_edge_count else 0.0
            reusable_bonus = 0.16 if item_id in reusable_labels else 0.0
            duplicate_cluster_penalty = 0.14 if _cluster_key(item) in seen_clusters else 0.0
            shortlist_score = max(
                0.0,
                min(
                    1.0,
                    float(item.get("capsuleFitScore") or 0.0) * 0.46
                    + normalized_edge_score * 0.2
                    + min(1.0, weighted_edge_scores.get(item_id, 0.0) / max(max_edge_count, 1)) * 0.08
                    + reusable_bonus
                    + _budget_contribution(item) * 0.1
                    + (0.08 if str(item.get("archetype") or "") in {"anchor", "supporting"} else 0.03)
                    - float(item.get("duplicationPenalty") or 0.0) * 0.35
                    - duplicate_cluster_penalty,
                ),
            )
            ranked_items.append(
                {
                    **item,
                    "shortlistScore": round(shortlist_score, 4),
                    "_strongEdgeCount": strong_edges,
                }
            )

        ranked_by_role[role] = sorted(
            ranked_items,
            key=lambda item: (
                float(item["shortlistScore"]),
                float(item.get("capsuleFitScore") or 0.0),
                float(item.get("score") or 0.0),
            ),
            reverse=True,
        )

    for role, items in ranked_by_role.items():
        available = len(items)
        if available == 0:
            continue
        target_min, target_max = _resolved_role_targets(role, available, len(all_items))
        if role not in CORE_ROLES:
            target_min = 0

        for item in items:
            if len(shortlist[role]) >= target_min:
                break
            cluster = _cluster_key(item)
            if cluster in seen_clusters and len(shortlist[role]) + 1 < target_min:
                continue
            reason_tags = _shortlist_reason_tags(
                item,
                strong_edges=int(item["_strongEdgeCount"]),
                reusable_label=reusable_labels.get(str(item["itemId"])),
                role_counts=role_counts_after,
            )
            shortlist[role].append({k: v for k, v in item.items() if not k.startswith("_")} | {"shortlistReasonTags": reason_tags})
            seen_clusters.add(cluster)
            role_counts_after[role] += 1

        for item in items:
            if len(shortlist[role]) >= target_max:
                break
            item_id = str(item["itemId"])
            if any(existing["itemId"] == item_id for existing in shortlist[role]):
                continue
            cluster = _cluster_key(item)
            if cluster in seen_clusters and role != "accessory":
                continue
            reason_tags = _shortlist_reason_tags(
                item,
                strong_edges=int(item["_strongEdgeCount"]),
                reusable_label=reusable_labels.get(item_id),
                role_counts=role_counts_after,
            )
            shortlist[role].append({k: v for k, v in item.items() if not k.startswith("_")} | {"shortlistReasonTags": reason_tags})
            seen_clusters.add(cluster)
            role_counts_after[role] += 1

    reusable_after = {
        str(item["itemId"])
        for role_items in shortlist.values()
        for item in role_items
        if str(item["itemId"]) in reusable_labels
    }
    role_counts_after = {role: len(items) for role, items in shortlist.items()}
    bottleneck_roles = [role for role in CORE_ROLES if role_counts_after.get(role, 0) == 0]

    top_count = role_counts_after.get("top", 0)
    bottom_count = role_counts_after.get("bottom", 0)
    shoes_count = role_counts_after.get("shoes", 0)
    outerwear_count = role_counts_after.get("outerwear", 0)
    feasible_look_count = min(
        max(0, top_count),
        max(0, bottom_count),
        max(1, shoes_count) if shoes_count > 0 else 0,
    )
    if outerwear_count > 0:
        feasible_look_count = min(4, feasible_look_count + 1)
    feasible_look_count = min(4, feasible_look_count)

    shortlist_items = [item for items in shortlist.values() for item in items]
    average_price_fit = (
        sum(float(item.get("priceFitScore") or 0.0) for item in shortlist_items) / len(shortlist_items)
        if shortlist_items
        else 0.0
    )
    budget_risk_level = "low"
    if average_price_fit < 0.55:
        budget_risk_level = "high"
    elif average_price_fit < 0.72:
        budget_risk_level = "medium"

    shortlist_summary = {
        "totalBefore": len(all_items),
        "totalAfter": len(shortlist_items),
        "roleCountsBefore": role_counts_before,
        "roleCountsAfter": role_counts_after,
        "reusableItemDensityBefore": round(len(reusable_labels) / max(len(all_items), 1), 4),
        "reusableItemDensityAfter": round(len(reusable_after) / max(len(shortlist_items), 1), 4) if shortlist_items else 0.0,
        "notes": notes,
    }
    shortlist_feasibility = {
        "feasibleLookCountEstimate": feasible_look_count,
        "reusableItemCount": len(reusable_after),
        "coreRoleCoverage": {role: role_counts_after.get(role, 0) for role in CORE_ROLES},
        "bottleneckRoles": bottleneck_roles,
        "budgetRiskLevel": budget_risk_level,
    }
    if feasible_look_count < 2:
        notes.append("Shortlist may be too narrow to support 2 looks")
    if bottleneck_roles:
        notes.append(f"Bottleneck roles: {', '.join(bottleneck_roles)}")

    shortlist_summary["notes"] = notes
    return shortlist, shortlist_summary, shortlist_feasibility
