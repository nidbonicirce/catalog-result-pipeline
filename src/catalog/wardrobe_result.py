from __future__ import annotations

from collections import Counter, defaultdict

from src.catalog.assembly import assemble_capsule
from src.catalog.candidate_pool import flatten_candidate_pool
from src.catalog.compatibility import build_compatibility_layer
from src.catalog.pruning import SHORTLIST_ROLE_TARGETS
from src.catalog.scoring import FX_TO_RUB


ROLE_ORDER = ("top", "bottom", "shoes", "outerwear", "accessory", "other")


def _build_item_map(grouped_items: dict[str, list[dict]]) -> dict[str, dict]:
    return {
        str(item["itemId"]): item
        for items in grouped_items.values()
        for item in items
    }


def _convert_rub_to_currency(value_rub: float, currency: str | None) -> float:
    code = (currency or "RUB").upper()
    rate = FX_TO_RUB.get(code, 1.0)
    if rate <= 0:
        return round(value_rub, 2)
    return round(value_rub / rate, 2)


def _build_reuse_maps(looks: list[dict]) -> tuple[dict[str, int], dict[str, list[str]]]:
    look_ids_by_item: defaultdict[str, list[str]] = defaultdict(list)
    for index, look in enumerate(looks, start=1):
        look_id = f"look_{index}"
        for item_id in look.get("items", []):
            look_ids_by_item[str(item_id)].append(look_id)
    look_count_by_item = {item_id: len(look_ids) for item_id, look_ids in look_ids_by_item.items()}
    return look_count_by_item, dict(look_ids_by_item)


def _style_summary(items: list[dict]) -> str:
    title_blob = " ".join(str(item.get("title") or "").lower() for item in items)
    category_blob = " ".join(str(item.get("category") or "").lower() for item in items)
    text = f"{title_blob} {category_blob}"

    casual = sum(keyword in text for keyword in ("hoodie", "jogger", "short", "sneaker", "track", "tee", "t-shirt"))
    smart = sum(keyword in text for keyword in ("shirt", "blazer", "trouser", "loafer", "tailored", "coat"))
    minimal = sum(keyword in text for keyword in ("black", "white", "beige", "grey", "gray", "ribbed", "linen", "straight"))

    scores = {
        "casual": casual,
        "smart": smart,
        "minimal": minimal,
    }
    top_style = max(scores, key=scores.get)
    if scores[top_style] == 0:
        return "Balanced everyday wardrobe"
    if top_style == "casual":
        return "Casual everyday wardrobe with easy layering"
    if top_style == "smart":
        return "Smart wardrobe with polished core pieces"
    return "Minimal wardrobe with versatile neutral staples"


def _build_why_included(item: dict, look_count: int) -> list[str]:
    tags: list[str] = []
    role = str(item.get("normalizedRole") or "other")
    archetype = str(item.get("archetype") or "")
    if look_count >= 2:
        tags.append("multi_look_reuse")
    if archetype in {"anchor", "supporting", "statement"}:
        tags.append(archetype)
    if role in {"top", "bottom", "shoes"}:
        tags.append(f"core_{role}")
    if float(item.get("priceFitScore") or 0.0) >= 0.78:
        tags.append("budget_fit")
    if float(item.get("capsuleFitScore") or 0.0) >= 0.9:
        tags.append("high_capsule_fit")
    return tags[:4] if tags else ["selected_for_balance"]


def _build_warnings(metrics: dict) -> list[str]:
    warnings: list[str] = []
    if not bool(metrics.get("budgetFit", True)):
        warnings.append("Wardrobe is over budget")
    if int(metrics.get("coreRoleCoverage", {}).get("shoes", 0)) == 0:
        warnings.append("Wardrobe has no shoes coverage")
    if int(metrics.get("shoesMissingCount", 0)) > 0:
        warnings.append("Some looks are missing shoes despite shoes being available")
    if float(metrics.get("lookDiversity", 1.0)) < 0.35:
        warnings.append("Look diversity is low")
    if not bool(metrics.get("structurallyValid", False)):
        warnings.append("Wardrobe is not structurally valid yet")
    return warnings


def build_wardrobe_result(
    *,
    grouped_items: dict[str, list[dict]],
    assembly: dict,
    budget: float | None = None,
    currency: str | None = None,
) -> dict:
    item_map = _build_item_map(grouped_items)
    look_count_by_item, look_ids_by_item = _build_reuse_maps(assembly.get("looks", []))

    looks: list[dict] = []
    for index, look in enumerate(assembly.get("looks", []), start=1):
        looks.append(
            {
                "lookId": f"look_{index}",
                "itemIds": [str(item_id) for item_id in look.get("items", [])],
                "roles": {role: str(item_id) for role, item_id in look.get("roles", {}).items()},
            }
        )

    unique_item_ids = []
    seen_item_ids: set[str] = set()
    for look in looks:
        for item_id in look["itemIds"]:
            if item_id not in seen_item_ids:
                seen_item_ids.add(item_id)
                unique_item_ids.append(item_id)

    items = []
    for item_id in unique_item_ids:
        item = item_map[item_id]
        look_ids = look_ids_by_item.get(item_id, [])
        items.append(
            {
                "itemId": item_id,
                "title": item.get("title"),
                "brand": item.get("brand"),
                "normalizedRole": item.get("normalizedRole"),
                "archetype": item.get("archetype"),
                "price": item.get("price"),
                "currency": item.get("currency"),
                "imageUrl": item.get("imageUrl"),
                "productUrl": item.get("productUrl"),
                "source": item.get("source"),
                "lookCount": len(look_ids),
                "lookIds": look_ids,
                "whyIncluded": _build_why_included(item, len(look_ids)),
            }
        )

    items.sort(
        key=lambda item: (
            -int(item["lookCount"]),
            ROLE_ORDER.index(str(item.get("normalizedRole") or "other")) if str(item.get("normalizedRole") or "other") in ROLE_ORDER else len(ROLE_ORDER),
            str(item.get("title") or ""),
        )
    )

    total_cost_rub = round(sum(float(item_map[item_id].get("price") or 0.0) for item_id in unique_item_ids), 2)
    budget_currency = (currency or "RUB").upper()
    total_cost = _convert_rub_to_currency(total_cost_rub, budget_currency)
    budget_value = float(budget or 0.0)
    budget_delta = round(total_cost - budget_value, 2) if budget is not None else round(total_cost, 2)

    role_counts = Counter(str(item.get("normalizedRole") or "other") for item in items)
    archetype_counts = Counter(str(item.get("archetype") or "supporting") for item in items)
    reused_item_count = sum(1 for item in items if int(item["lookCount"]) >= 2)
    metrics = assembly.get("metrics", {})
    most_reused = [item["itemId"] for item in items if int(item["lookCount"]) == max((int(it["lookCount"]) for it in items), default=0)]

    return {
        "looks": looks,
        "items": items,
        "budgetSummary": {
            "budget": budget,
            "currency": budget_currency,
            "totalCost": total_cost,
            "budgetFit": bool(metrics.get("budgetFit", False)),
            "budgetDelta": budget_delta,
        },
        "reuseMap": [
            {"itemId": item["itemId"], "lookCount": item["lookCount"]}
            for item in items
        ],
        "roleSummary": {
            "countsByRole": dict(role_counts),
            "countsByArchetype": dict(archetype_counts),
        },
        "userFacingSummary": {
            "lookCount": len(looks),
            "itemCount": len(items),
            "reusedItemCount": reused_item_count,
            "styleSummary": _style_summary(items),
            "strengths": [
                summary
                for summary in (
                    f"{reused_item_count} reused items across looks" if reused_item_count else None,
                    "Core roles are covered" if role_counts.get("top", 0) and role_counts.get("bottom", 0) else None,
                    f"Most reused items: {', '.join(most_reused[:2])}" if most_reused else None,
                )
                if summary
            ],
        },
        "warnings": _build_warnings(metrics),
    }


def build_replacement_shortlist(
    *,
    pool: dict[str, list[dict]],
    shortlist: dict[str, list[dict]],
    current_item_ids: list[str],
    remove_item_id: str,
) -> dict[str, list[dict]]:
    source = shortlist if any(shortlist.values()) else pool
    source_item_map = _build_item_map({**pool, **shortlist})
    preserved_ids = [item_id for item_id in current_item_ids if item_id != remove_item_id]
    removed_role = str(source_item_map.get(remove_item_id, {}).get("normalizedRole") or "other")

    adjusted: dict[str, list[dict]] = {}
    for role in ROLE_ORDER:
        items = list(source.get(role, []))
        if not items:
            adjusted[role] = []
            continue
        keep = [item for item in items if str(item["itemId"]) in preserved_ids]
        fill = [item for item in items if str(item["itemId"]) not in preserved_ids and str(item["itemId"]) != remove_item_id]
        _, role_max = SHORTLIST_ROLE_TARGETS.get(role, (0, 1))
        target_size = max(len(keep) + (2 if role == removed_role else 1), min(role_max, len(items)))
        adjusted[role] = (keep + fill)[:target_size]
    return adjusted


def replace_wardrobe_item(
    *,
    pool: dict[str, list[dict]],
    shortlist: dict[str, list[dict]],
    current_item_ids: list[str],
    remove_item_id: str,
    budget: float | None = None,
    currency: str | None = None,
) -> tuple[dict, dict]:
    replacement_shortlist = build_replacement_shortlist(
        pool=pool,
        shortlist=shortlist,
        current_item_ids=current_item_ids,
        remove_item_id=remove_item_id,
    )
    replacement_edges, _summary, _reusable = build_compatibility_layer(
        flatten_candidate_pool(replacement_shortlist),
        budget=budget,
        currency=currency,
    )
    replacement_assembly = assemble_capsule(
        replacement_shortlist,
        replacement_edges,
        budget=budget,
        currency=currency,
    )
    return (
        build_wardrobe_result(
            grouped_items=replacement_shortlist,
            assembly=replacement_assembly,
            budget=budget,
            currency=currency,
        ),
        replacement_assembly,
    )
