from __future__ import annotations

from src.catalog.roles import NORMALIZED_ROLES, build_role_distribution, normalize_role
from src.catalog.scoring import compute_candidate_scores


DEFAULT_ROLE_LIMITS = {
    "top": 20,
    "bottom": 20,
    "shoes": 12,
    "outerwear": 10,
    "accessory": 8,
    "other": 8,
}


def attach_normalized_roles(rows: list[dict]) -> list[dict]:
    return [
        {
            **row,
            "normalizedRole": normalize_role(
                category=row.get("category"),
                title=row.get("title"),
                brand=row.get("brand"),
            ),
        }
        for row in rows
    ]


def shape_candidate_pool(
    rows: list[dict],
    limits: dict[str, int] | None = None,
    *,
    budget: float | None = None,
    budget_currency: str | None = None,
) -> tuple[dict[str, list[dict]], dict]:
    resolved_limits = {**DEFAULT_ROLE_LIMITS, **(limits or {})}
    with_roles = compute_candidate_scores(
        attach_normalized_roles(rows),
        budget=budget,
        budget_currency=budget_currency,
    )
    role_counts_before = build_role_distribution(with_roles)
    grouped: dict[str, list[dict]] = {role: [] for role in NORMALIZED_ROLES}
    notes: list[str] = []
    unclassified_count = 0

    for row in with_roles:
        role = str(row["normalizedRole"])
        if role not in grouped:
            role = "other"
            unclassified_count += 1

        limit = resolved_limits.get(role, resolved_limits["other"])
        if len(grouped[role]) < limit:
            grouped[role].append(row)

    role_counts_after = {role: len(items) for role, items in grouped.items()}

    dominant_role = max(role_counts_after, key=role_counts_after.get, default="other")
    dominant_count = role_counts_after.get(dominant_role, 0)
    total_count = sum(role_counts_after.values())
    if total_count > 0 and dominant_count / total_count > 0.7:
        notes.append(f"Pool is heavily concentrated in role '{dominant_role}'")

    for required_role in ("top", "bottom", "shoes"):
        if role_counts_after.get(required_role, 0) == 0:
            notes.append(f"No candidates available for role '{required_role}'")

    debug = {
        "roleCountsBefore": role_counts_before,
        "roleCountsAfter": role_counts_after,
        "unclassifiedCount": unclassified_count,
        "averageCapsuleFitScoreByRole": {
            role: round(
                sum(float(item.get("capsuleFitScore") or 0.0) for item in items) / len(items),
                4,
            )
            if items
            else 0.0
            for role, items in grouped.items()
        },
        "archetypeCounts": {
            archetype: sum(1 for items in grouped.values() for item in items if item.get("archetype") == archetype)
            for archetype in ("anchor", "supporting", "statement", "filler")
        },
        "notes": notes,
    }
    return grouped, debug


def flatten_candidate_pool(pool: dict[str, list[dict]]) -> list[dict]:
    return [item for items in pool.values() for item in items]
