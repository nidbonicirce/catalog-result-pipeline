from __future__ import annotations


NORMALIZED_ROLES = ("top", "bottom", "shoes", "outerwear", "accessory", "other")


def normalize_role(category: str | None, title: str | None, brand: str | None = None) -> str:
    del brand

    normalized_category = (category or "").strip().lower()
    normalized_title = (title or "").strip().lower()

    if normalized_category in {"top", "bottom", "shoes", "outerwear", "accessory"}:
        return normalized_category

    if normalized_category in {"bag", "jewelry", "watch", "belt"}:
        return "accessory"

    shoes_keywords = ("shoe", "sneaker", "boot", "loafer", "heel", "trainer", "sandals", "clog", "mule")
    bottom_keywords = ("jean", "trouser", "pants", "short", "skirt", "legging", "jogger", "cargo")
    outerwear_keywords = ("coat", "jacket", "blazer", "cardigan", "parka", "puffer", "bomber", "windbreaker")
    accessory_keywords = ("cap", "hat", "scarf", "belt", "watch", "sock", "glove", "sunglasses", "bag", "tote")
    top_keywords = ("shirt", "tee", "t-shirt", "hoodie", "sweater", "jumper", "top", "polo", "blouse", "vest")

    if any(keyword in normalized_title for keyword in shoes_keywords):
        return "shoes"
    if any(keyword in normalized_title for keyword in bottom_keywords):
        return "bottom"
    if any(keyword in normalized_title for keyword in outerwear_keywords):
        return "outerwear"
    if any(keyword in normalized_title for keyword in accessory_keywords):
        return "accessory"
    if any(keyword in normalized_title for keyword in top_keywords):
        return "top"

    return "other"


def build_role_distribution(rows: list[dict]) -> dict[str, int]:
    distribution = {role: 0 for role in NORMALIZED_ROLES}
    for row in rows:
        role = str(row.get("normalizedRole") or "other")
        distribution[role] = distribution.get(role, 0) + 1
    return distribution
