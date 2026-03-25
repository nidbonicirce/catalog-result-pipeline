from __future__ import annotations

from collections import Counter
from itertools import islice

from src.catalog.capsule_scoring import score_capsule
from src.catalog.scoring import FX_TO_RUB


NEUTRAL_TOKENS = (
    "black",
    "white",
    "grey",
    "gray",
    "beige",
    "cream",
    "stone",
    "taupe",
    "brown",
    "navy",
    "charcoal",
    "ecru",
    "neutral",
)
ACCENT_TOKENS = ("red", "green", "yellow", "orange", "pink", "purple", "lilac", "metallic", "gold", "silver")
STATEMENT_TOKENS = ("graphic", "print", "printed", "logo", "check", "checked", "stripe", "striped", "animal", "leopard", "sequin", "borg", "bold")
STYLE_FAMILY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "casual": ("hoodie", "tee", "t-shirt", "jean", "denim", "sneaker", "short", "jogger", "overshirt", "zip"),
    "smart": ("tailored", "shirt", "loafer", "trouser", "blazer", "coat", "linen", "oxford", "classic"),
    "sport": ("trainer", "track", "athletic", "running", "jersey", "speedcat", "puma", "adidas"),
    "minimal": ("minimal", "clean", "plain", "basic", "neutral", "ribbed", "straight", "classic"),
}
BASE_TOP_TOKENS = ("tee", "t-shirt", "shirt", "polo", "sweater", "jumper", "knit", "top", "blouse", "vest")
MID_LAYER_TOKENS = ("hoodie", "overshirt", "zip", "sweatshirt", "cardigan", "fleece", "track top")
HEAVY_WEIGHT_TOKENS = ("puffer", "coat", "parka", "boot", "borg", "bomber", "jacket")
LIGHT_WEIGHT_TOKENS = ("tee", "t-shirt", "shirt", "linen", "short", "blouse", "tank")


def _edge_key(item_a: str, item_b: str) -> tuple[str, str]:
    return tuple(sorted((item_a, item_b)))


def _pair_score(pair_lookup: dict[tuple[str, str], dict], item_a: str | None, item_b: str | None) -> float:
    if not item_a or not item_b:
        return 0.0
    edge = pair_lookup.get(_edge_key(item_a, item_b))
    return float(edge.get("pairCompatibilityScore") or 0.0) if edge else 0.0


def _average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _item_text(item: dict) -> str:
    return " ".join(
        [
            str(item.get("title") or "").lower(),
            str(item.get("category") or "").lower(),
            str(item.get("brand") or "").lower(),
        ]
    )


def _style_families(item: dict) -> set[str]:
    text = _item_text(item)
    families = {
        family
        for family, keywords in STYLE_FAMILY_KEYWORDS.items()
        if any(keyword in text for keyword in keywords)
    }
    return families or {"casual"}


def _dominant_style(items: list[dict]) -> str:
    style_counts: Counter[str] = Counter()
    for item in items:
        style_counts.update(_style_families(item))
    return style_counts.most_common(1)[0][0] if style_counts else "casual"


def _layer_kind(item: dict) -> str:
    role = str(item.get("normalizedRole") or "other")
    if role != "top":
        return role
    text = _item_text(item)
    if any(token in text for token in MID_LAYER_TOKENS):
        return "midLayer"
    if any(token in text for token in BASE_TOP_TOKENS):
        return "baseTop"
    return "baseTop"


def _is_statement(item: dict) -> bool:
    if str(item.get("archetype") or "") == "statement":
        return True
    text = _item_text(item)
    statement_hit = any(token in text for token in STATEMENT_TOKENS)
    accent_hit = any(token in text for token in ACCENT_TOKENS)
    neutral_hit = any(token in text for token in NEUTRAL_TOKENS)
    return statement_hit or (accent_hit and not neutral_hit)


def _is_neutral(item: dict) -> bool:
    return any(token in _item_text(item) for token in NEUTRAL_TOKENS)


def _visual_weight(item: dict) -> str:
    text = _item_text(item)
    if any(token in text for token in HEAVY_WEIGHT_TOKENS):
        return "heavy"
    if any(token in text for token in LIGHT_WEIGHT_TOKENS):
        return "light"
    return "medium"


def _style_cohesion(items: list[dict]) -> float:
    if not items:
        return 0.0
    families = [_style_families(item) for item in items]
    dominant = _dominant_style(items)
    shared_count = sum(1 for family_set in families if dominant in family_set)
    cohesion = 0.52 + (shared_count / len(items)) * 0.28
    all_families = set().union(*families)
    if "smart" in all_families and "sport" in all_families:
        cohesion -= 0.2
    statement_count = sum(1 for item in items if _is_statement(item))
    if statement_count > 1:
        cohesion -= 0.18
    accent_count = sum(1 for item in items if any(token in _item_text(item) for token in ACCENT_TOKENS))
    if accent_count > 1:
        cohesion -= 0.08
    heavy_count = sum(1 for item in items if _visual_weight(item) == "heavy")
    if heavy_count >= 3:
        cohesion -= 0.16
    elif heavy_count == 2 and all(_visual_weight(item) != "light" for item in items):
        cohesion -= 0.08
    return max(0.0, min(1.0, cohesion))


def _stylist_realism(items: list[dict]) -> float:
    if not items:
        return 0.0
    score = 0.78
    statement_count = sum(1 for item in items if _is_statement(item))
    if statement_count > 1:
        score -= 0.24
    if statement_count == 1:
        neutral_support = sum(1 for item in items if not _is_statement(item) and _is_neutral(item))
        if neutral_support < max(1, len(items) - 2):
            score -= 0.14
    all_families = set().union(*(_style_families(item) for item in items))
    if "smart" in all_families and "sport" in all_families:
        score -= 0.22
    role_map = {str(item.get("normalizedRole") or "other"): item for item in items}
    shoes = role_map.get("shoes")
    bottom = role_map.get("bottom")
    if shoes and bottom:
        shoes_text = _item_text(shoes)
        bottom_text = _item_text(bottom)
        if ("loafer" in shoes_text or "heel" in shoes_text) and any(token in bottom_text for token in ("jogger", "track", "athletic")):
            score -= 0.24
        if "trainer" in shoes_text and any(token in bottom_text for token in ("tailored", "formal")) and "sport" not in _style_families(shoes):
            score -= 0.12
    return max(0.0, min(1.0, score))


def _estimate_budget_rub(budget: float | None, currency: str | None) -> float | None:
    if budget is None or budget <= 0:
        return None
    return float(budget) * FX_TO_RUB.get((currency or "RUB").upper(), 1.0)


def _look_budget_headroom(items: list[dict], budget_rub: float | None, target_look_count: int) -> float:
    if not budget_rub or target_look_count <= 0:
        return 0.5
    target_per_look = max(3200.0, budget_rub / target_look_count)
    total_price = sum(float(item.get("price") or 0.0) for item in items)
    gap = abs(total_price - target_per_look) / target_per_look
    score = 1.0 - min(0.6, gap)
    if total_price > target_per_look * 1.18:
        score -= 0.18
    return max(0.0, min(1.0, score))


def _build_item_map(shortlist: dict[str, list[dict]]) -> dict[str, dict]:
    return {
        str(item["itemId"]): item
        for items in shortlist.values()
        for item in items
    }


def _build_edge_lookup(edges: list[dict]) -> dict[tuple[str, str], dict]:
    return {
        _edge_key(str(edge["itemAId"]), str(edge["itemBId"])): edge
        for edge in edges
    }


def _pick_best_shoes(bottom: dict, top: dict, shoes_items: list[dict], pair_lookup: dict[tuple[str, str], dict]) -> dict | None:
    best = None
    best_score = float("-inf")
    budget_score = _look_budget_headroom([top, bottom], None, 1)
    for shoes in shoes_items:
        score = (
            _average([
                _pair_score(pair_lookup, str(bottom["itemId"]), str(shoes["itemId"])),
                _pair_score(pair_lookup, str(top["itemId"]), str(shoes["itemId"])),
                float(shoes.get("capsuleFitScore") or 0.0),
            ]) * 0.6
            + _style_cohesion([top, bottom, shoes]) * 0.22
            + _stylist_realism([top, bottom, shoes]) * 0.12
            + budget_score * 0.06
        )
        if score > best_score:
            best_score = score
            best = shoes
    return best if best_score >= 0.5 else None


def _pick_best_outerwear(bottom: dict, top: dict, outerwear_items: list[dict], pair_lookup: dict[tuple[str, str], dict]) -> dict | None:
    best = None
    best_score = float("-inf")
    for outerwear in outerwear_items:
        score = (
            _average([
                _pair_score(pair_lookup, str(top["itemId"]), str(outerwear["itemId"])),
                _pair_score(pair_lookup, str(bottom["itemId"]), str(outerwear["itemId"])),
                float(outerwear.get("capsuleFitScore") or 0.0),
            ]) * 0.58
            + _style_cohesion([top, bottom, outerwear]) * 0.24
            + _stylist_realism([top, bottom, outerwear]) * 0.18
        )
        if score > best_score:
            best_score = score
            best = outerwear
    return best if best_score >= 0.56 else None


def _pick_best_mid_layer(bottom: dict, top: dict, top_items: list[dict], pair_lookup: dict[tuple[str, str], dict]) -> dict | None:
    best = None
    best_score = float("-inf")
    for mid_layer in top_items:
        if str(mid_layer["itemId"]) == str(top["itemId"]) or _layer_kind(mid_layer) != "midLayer":
            continue
        score = (
            _average([
                _pair_score(pair_lookup, str(top["itemId"]), str(mid_layer["itemId"])),
                _pair_score(pair_lookup, str(bottom["itemId"]), str(mid_layer["itemId"])),
                float(mid_layer.get("capsuleFitScore") or 0.0),
            ]) * 0.56
            + _style_cohesion([top, bottom, mid_layer]) * 0.24
            + _stylist_realism([top, bottom, mid_layer]) * 0.2
        )
        if score > best_score:
            best_score = score
            best = mid_layer
    return best if best_score >= 0.56 else None


def _pick_best_accessory(core_items: list[dict], accessory_items: list[dict], pair_lookup: dict[tuple[str, str], dict]) -> dict | None:
    best = None
    best_score = float("-inf")
    for accessory in accessory_items:
        compatibility_values = [
            _pair_score(pair_lookup, str(core_item["itemId"]), str(accessory["itemId"]))
            for core_item in core_items
        ]
        score = (
            _average(compatibility_values + [float(accessory.get("capsuleFitScore") or 0.0)]) * 0.58
            + _style_cohesion(core_items + [accessory]) * 0.22
            + _stylist_realism(core_items + [accessory]) * 0.12
            + (0.08 if not _is_statement(accessory) else -0.08)
        )
        if score > best_score:
            best_score = score
            best = accessory
    return best if best_score >= 0.6 else None


def _archetype_balance(items: list[dict]) -> float:
    archetypes = [str(item.get("archetype") or "supporting") for item in items]
    statement_count = sum(1 for archetype in archetypes if archetype == "statement")
    anchor_count = sum(1 for archetype in archetypes if archetype == "anchor")
    if statement_count >= 2:
        return 0.32
    if anchor_count >= 2 and statement_count <= 1:
        return 0.92
    if anchor_count >= 1:
        return 0.84
    return 0.68


def _validate_look(
    items_by_role: dict[str, dict | None],
    *,
    shoes_available: bool,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    base_top = items_by_role.get("top")
    bottom = items_by_role.get("bottom")
    shoes = items_by_role.get("shoes")
    mid_layer = items_by_role.get("midLayer")
    outerwear = items_by_role.get("outerwear")
    accessory = items_by_role.get("accessory")
    items = [item for item in items_by_role.values() if item is not None]

    item_ids = [str(item["itemId"]) for item in items]
    if len(item_ids) != len(set(item_ids)):
        reasons.append("duplicate_item")
    if not base_top:
        reasons.append("missing_base_top")
    elif _layer_kind(base_top) != "baseTop":
        reasons.append("top_not_base")
    if not bottom:
        reasons.append("missing_bottom")
    if shoes_available and not shoes:
        reasons.append("missing_shoes")
    if mid_layer and _layer_kind(mid_layer) != "midLayer":
        reasons.append("invalid_mid_layer")
    if outerwear and str(outerwear.get("normalizedRole") or "") != "outerwear":
        reasons.append("invalid_outerwear")
    if accessory and str(accessory.get("normalizedRole") or "") != "accessory":
        reasons.append("invalid_accessory")
    if int(base_top is not None) + int(mid_layer is not None) + int(outerwear is not None) > 3:
        reasons.append("too_many_top_layers")
    if sum(1 for item in items if _is_statement(item)) > 1:
        reasons.append("too_many_statements")
    if _style_cohesion(items) < 0.52:
        reasons.append("low_style_cohesion")
    if _stylist_realism(items) < 0.52:
        reasons.append("low_realism")
    if sum(1 for item in items if _visual_weight(item) == "heavy") >= 3:
        reasons.append("too_heavy")

    return (len(reasons) == 0), reasons


def _repair_look(
    items_by_role: dict[str, dict | None],
    *,
    shoes_available: bool,
) -> tuple[dict[str, dict | None], list[str]]:
    repaired = dict(items_by_role)
    reasons: list[str] = []
    removable_order = ("accessory", "outerwear", "midLayer")

    for _ in range(3):
        valid, current_reasons = _validate_look(repaired, shoes_available=shoes_available)
        if valid:
            return repaired, reasons
        reasons = current_reasons
        removed = False
        if {"too_many_statements", "low_style_cohesion", "low_realism", "too_heavy"} & set(current_reasons):
            for role in removable_order:
                item = repaired.get(role)
                if item is None:
                    continue
                if role == "accessory" or _is_statement(item) or _visual_weight(item) == "heavy":
                    repaired[role] = None
                    removed = True
                    break
        if not removed:
            break

    return repaired, reasons


def _look_score(
    items_by_role: dict[str, dict | None],
    pair_lookup: dict[tuple[str, str], dict],
    shoes_available: bool,
    *,
    budget_rub: float | None,
    target_look_count: int,
) -> float:
    top = items_by_role.get("top")
    bottom = items_by_role.get("bottom")
    shoes = items_by_role.get("shoes")
    mid_layer = items_by_role.get("midLayer")
    outerwear = items_by_role.get("outerwear")
    accessory = items_by_role.get("accessory")

    pair_scores = [
        _pair_score(pair_lookup, str(top["itemId"]), str(bottom["itemId"])) if top and bottom else 0.0,
    ]
    if shoes:
        pair_scores.append(_pair_score(pair_lookup, str(bottom["itemId"]), str(shoes["itemId"])) if bottom else 0.0)
        pair_scores.append(_pair_score(pair_lookup, str(top["itemId"]), str(shoes["itemId"])) if top else 0.0)
    elif shoes_available:
        pair_scores.append(0.0)
    if mid_layer:
        pair_scores.append(_pair_score(pair_lookup, str(top["itemId"]), str(mid_layer["itemId"])) if top else 0.0)
    if outerwear:
        pair_scores.append(max(
            _pair_score(pair_lookup, str(top["itemId"]), str(outerwear["itemId"])) if top else 0.0,
            _pair_score(pair_lookup, str(bottom["itemId"]), str(outerwear["itemId"])) if bottom else 0.0,
        ))
    if accessory:
        pair_scores.append(max(
            _pair_score(pair_lookup, str(top["itemId"]), str(accessory["itemId"])) if top else 0.0,
            _pair_score(pair_lookup, str(bottom["itemId"]), str(accessory["itemId"])) if bottom else 0.0,
        ))

    items = [item for item in items_by_role.values() if item]
    capsule_fit = _average([float(item.get("capsuleFitScore") or 0.0) for item in items])
    style_cohesion = _style_cohesion(items)
    realism = _stylist_realism(items)
    budget_fit = _look_budget_headroom(items, budget_rub, target_look_count)
    score = (
        _average(pair_scores) * 0.34
        + capsule_fit * 0.2
        + style_cohesion * 0.18
        + realism * 0.14
        + _archetype_balance(items) * 0.1
        + budget_fit * 0.04
        + (0.05 if (mid_layer or outerwear) and budget_fit >= 0.55 else 0.0)
    )
    if shoes_available and not shoes:
        score -= 0.18
    if sum(1 for item in items if _is_statement(item)) > 1:
        score -= 0.22
    return max(0.0, min(1.0, score))


def generate_look_candidates(
    shortlist: dict[str, list[dict]],
    compatibility_edges: list[dict],
    *,
    budget: float | None = None,
    currency: str | None = None,
) -> list[dict]:
    tops = shortlist.get("top", [])
    bottoms = shortlist.get("bottom", [])
    shoes_items = shortlist.get("shoes", [])
    outerwear_items = shortlist.get("outerwear", [])
    accessory_items = shortlist.get("accessory", [])
    shoes_available = len(shoes_items) > 0

    pair_lookup = _build_edge_lookup(compatibility_edges)
    budget_rub = _estimate_budget_rub(budget, currency)
    target_look_count = 4 if (budget_rub or 0) >= 28000 else 3 if (budget_rub or 0) >= 16000 else 2
    base_tops = [item for item in tops if _layer_kind(item) == "baseTop"]
    top_bottom_edges = [
        edge for edge in compatibility_edges
        if edge.get("pairType") == "top-bottom"
    ]
    top_bottom_edges.sort(key=lambda edge: float(edge.get("pairCompatibilityScore") or 0.0), reverse=True)

    candidates: list[dict] = []
    seen_signatures: set[tuple[str, ...]] = set()
    for edge in top_bottom_edges[:24]:
        item_a = str(edge["itemAId"])
        item_b = str(edge["itemBId"])
        top = next((item for item in tops if str(item["itemId"]) in {item_a, item_b}), None)
        bottom = next((item for item in bottoms if str(item["itemId"]) in {item_a, item_b}), None)
        if not top or not bottom:
            continue

        base_top = top if _layer_kind(top) == "baseTop" else None
        anchor_mid_layer = top if _layer_kind(top) == "midLayer" else None
        if base_top is None:
            fallback_base = None
            fallback_score = float("-inf")
            for candidate_top in base_tops:
                score = _pair_score(pair_lookup, str(candidate_top["itemId"]), str(bottom["itemId"]))
                if score > fallback_score:
                    fallback_score = score
                    fallback_base = candidate_top
            if fallback_base is None or fallback_score < 0.58:
                continue
            base_top = fallback_base

        shoes = _pick_best_shoes(bottom, base_top, shoes_items, pair_lookup) if shoes_items else None
        mid_layer = anchor_mid_layer if anchor_mid_layer and str(anchor_mid_layer["itemId"]) != str(base_top["itemId"]) else None
        if mid_layer is None:
            mid_layer = _pick_best_mid_layer(bottom, base_top, tops, pair_lookup) if tops else None
        outerwear = _pick_best_outerwear(bottom, base_top, outerwear_items, pair_lookup) if outerwear_items else None
        core_items = [base_top, bottom] + ([shoes] if shoes else []) + ([mid_layer] if mid_layer else []) + ([outerwear] if outerwear else [])
        accessory = _pick_best_accessory(core_items, accessory_items, pair_lookup) if accessory_items else None

        items_by_role = {
            "top": base_top,
            "bottom": bottom,
            "shoes": shoes,
            "midLayer": mid_layer,
            "outerwear": outerwear,
            "accessory": accessory,
        }
        items_by_role, repair_reasons = _repair_look(items_by_role, shoes_available=shoes_available)
        valid, _reasons = _validate_look(items_by_role, shoes_available=shoes_available)
        if not valid:
            continue

        item_ids = [str(item["itemId"]) for item in items_by_role.values() if item]
        signature = tuple(sorted(item_ids))
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)

        candidates.append(
            {
                "items": item_ids,
                "roles": {
                    role: str(item["itemId"])
                    for role, item in items_by_role.items()
                    if item is not None
                },
                "lookScore": round(
                    _look_score(
                        items_by_role,
                        pair_lookup,
                        shoes_available,
                        budget_rub=budget_rub,
                        target_look_count=target_look_count,
                    ),
                    4,
                ),
                "repairNotes": repair_reasons,
            }
        )

    return sorted(candidates, key=lambda candidate: float(candidate["lookScore"]), reverse=True)


def _enrich_looks(looks: list[dict]) -> tuple[list[dict], Counter[str], set[str]]:
    item_usage: Counter[str] = Counter()
    unique_items: set[str] = set()
    for look in looks:
        for item_id in look["items"]:
            item_usage[str(item_id)] += 1
            unique_items.add(str(item_id))

    enriched = [
        {
            **look,
            "reusedItems": [item_id for item_id in look["items"] if item_usage[str(item_id)] > 1],
        }
        for look in looks
    ]
    return enriched, item_usage, unique_items


def _greedy_capsule(candidates: list[dict]) -> list[dict]:
    selected_looks: list[dict] = []
    unique_items: set[str] = set()

    for candidate in candidates:
        if len(selected_looks) >= 4:
            break
        candidate_items = [str(item_id) for item_id in candidate["items"]]
        candidate_unique = set(candidate_items)
        overlap = len(candidate_unique & unique_items)
        new_items = len(candidate_unique - unique_items)
        selection_score = float(candidate["lookScore"]) + overlap * 0.06 - new_items * 0.035
        if overlap == 0 and selected_looks:
            selection_score -= 0.05
        if selection_score < 0.54:
            continue
        if len(unique_items | candidate_unique) > 12:
            continue
        if not selected_looks or overlap > 0 or len(selected_looks) < 2:
            selected_looks.append({**candidate, "selectionScore": round(selection_score, 4)})
            unique_items |= candidate_unique

    if len(selected_looks) < 2:
        for candidate in candidates:
            if len(selected_looks) >= 2:
                break
            if any(existing["items"] == candidate["items"] for existing in selected_looks):
                continue
            candidate_unique = set(str(item_id) for item_id in candidate["items"])
            if len(unique_items | candidate_unique) > 12:
                continue
            selected_looks.append({**candidate, "selectionScore": round(float(candidate["lookScore"]), 4)})
            unique_items |= candidate_unique
    return selected_looks


def _beam_capsules(candidates: list[dict], width: int = 10) -> list[list[dict]]:
    states: list[list[dict]] = [[]]
    for candidate in islice(candidates, 0, 14):
        next_states = list(states)
        for state in states:
            if len(state) >= 4:
                continue
            if any(existing["items"] == candidate["items"] for existing in state):
                continue
            candidate_unique = {str(item_id) for item_id in candidate["items"]}
            state_unique = {str(item_id) for look in state for item_id in look["items"]}
            if len(state_unique | candidate_unique) > 12:
                continue
            next_states.append(state + [{**candidate, "selectionScore": round(float(candidate["lookScore"]), 4)}])

        def state_rank(state: list[dict]) -> tuple[float, float, int]:
            if not state:
                return (0.0, 0.0, 0)
            scores = [float(look["lookScore"]) for look in state]
            unique_items = {str(item_id) for look in state for item_id in look["items"]}
            reuse_bonus = (sum(len(look["items"]) for look in state) - len(unique_items)) * 0.04
            return (sum(scores) + reuse_bonus, _average(scores), -len(unique_items))

        unique_state_keys: set[tuple[tuple[str, ...], ...]] = set()
        deduped_states: list[list[dict]] = []
        for state in sorted(next_states, key=state_rank, reverse=True):
            key = tuple(sorted(tuple(sorted(look["items"])) for look in state))
            if key in unique_state_keys:
                continue
            unique_state_keys.add(key)
            deduped_states.append(state)
            if len(deduped_states) >= width:
                break
        states = deduped_states
    return [state for state in states if 2 <= len(state) <= 4]


def _local_swap_capsules(candidates: list[dict], seed: list[dict]) -> list[list[dict]]:
    if not seed:
        return []

    variants: list[list[dict]] = []
    seed_signatures = {tuple(sorted(look["items"])) for look in seed}
    candidate_pool = list(islice(candidates, 0, 12))

    for replace_index in range(len(seed)):
        base = [look for index, look in enumerate(seed) if index != replace_index]
        base_unique = {str(item_id) for look in base for item_id in look["items"]}
        for candidate in candidate_pool:
            candidate_signature = tuple(sorted(candidate["items"]))
            if candidate_signature in seed_signatures:
                continue
            candidate_unique = {str(item_id) for item_id in candidate["items"]}
            if len(base_unique | candidate_unique) > 12:
                continue
            variants.append(base + [{**candidate, "selectionScore": round(float(candidate["lookScore"]), 4)}])
    return variants


def _score_capsule_candidate(
    looks: list[dict],
    *,
    shortlist: dict[str, list[dict]],
    item_map: dict[str, dict],
    budget: float | None,
    currency: str | None,
) -> tuple[dict, float]:
    enriched_looks, _item_usage, _unique_items = _enrich_looks(looks)
    return score_capsule(
        looks=enriched_looks,
        shortlist=shortlist,
        item_map=item_map,
        budget=budget,
        currency=currency,
    )


def assemble_capsule(
    shortlist: dict[str, list[dict]],
    compatibility_edges: list[dict],
    *,
    budget: float | None = None,
    currency: str | None = None,
) -> dict:
    item_map = _build_item_map(shortlist)
    candidates = generate_look_candidates(
        shortlist,
        compatibility_edges,
        budget=budget,
        currency=currency,
    )
    if not candidates:
        metrics, capsule_score = score_capsule(
            looks=[],
            shortlist=shortlist,
            item_map=item_map,
            budget=budget,
            currency=currency,
        )
        return {
            "looks": [],
            "summary": {
                "lookCount": metrics["lookCount"],
                "totalItems": metrics["totalItems"],
                "reuseRatio": metrics["reuseRatio"],
                "budgetFit": metrics["budgetFit"],
                "budgetUsed": metrics["budgetUsed"],
                "averageLookScore": metrics["averageLookScore"],
                "structurallyValid": metrics["structurallyValid"],
                "lookDiversity": metrics["lookDiversity"],
                "capsuleCompactness": metrics["capsuleCompactness"],
            },
            "metrics": metrics,
            "capsuleScore": capsule_score,
            "selectionMethod": "none",
            "baseline": None,
            "debugNotes": ["No valid look candidates"],
        }

    greedy_looks = _greedy_capsule(candidates)
    greedy_metrics, greedy_score = _score_capsule_candidate(
        greedy_looks,
        shortlist=shortlist,
        item_map=item_map,
        budget=budget,
        currency=currency,
    )
    best = {
        "looks": greedy_looks,
        "metrics": greedy_metrics,
        "capsuleScore": greedy_score,
        "selectionMethod": "greedy",
        "debugNotes": [f"Started from greedy baseline with {len(greedy_looks)} looks"],
    }

    for method_name, states in (
        ("beam-search", _beam_capsules(candidates)),
        ("local-swap", _local_swap_capsules(candidates, greedy_looks)),
    ):
        for state in states:
            metrics, score = _score_capsule_candidate(
                state,
                shortlist=shortlist,
                item_map=item_map,
                budget=budget,
                currency=currency,
            )
            if score > best["capsuleScore"] + 0.01:
                best = {
                    "looks": state,
                    "metrics": metrics,
                    "capsuleScore": score,
                    "selectionMethod": method_name,
                    "debugNotes": [f"{method_name} improved capsule score from {best['capsuleScore']:.4f} to {score:.4f}"],
                }

    looks, item_usage, unique_items = _enrich_looks(best["looks"])
    summary = {
        "lookCount": best["metrics"]["lookCount"],
        "totalItems": best["metrics"]["totalItems"],
        "reuseRatio": best["metrics"]["reuseRatio"],
        "budgetFit": best["metrics"]["budgetFit"],
        "budgetUsed": best["metrics"]["budgetUsed"],
        "averageLookScore": best["metrics"]["averageLookScore"],
        "structurallyValid": best["metrics"]["structurallyValid"],
        "lookDiversity": best["metrics"]["lookDiversity"],
        "capsuleCompactness": best["metrics"]["capsuleCompactness"],
    }
    return {
        "looks": [
            {
                **look,
                "selectionScore": round(float(look.get("selectionScore") or look.get("lookScore") or 0.0), 4),
            }
            for look in looks
        ],
        "summary": summary,
        "metrics": best["metrics"],
        "capsuleScore": best["capsuleScore"],
        "selectionMethod": best["selectionMethod"],
        "baseline": {
            "selectionMethod": "greedy",
            "capsuleScore": greedy_score,
            "metrics": greedy_metrics,
        },
        "debugNotes": best["debugNotes"] + [f"Unique items: {len(unique_items)}", f"Repeated slots: {sum(item_usage.values()) - len(unique_items)}"],
    }
