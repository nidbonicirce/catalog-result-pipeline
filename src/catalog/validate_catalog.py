from __future__ import annotations

from pathlib import Path


REQUIRED_FIELDS = {
    "item_id",
    "title",
    "brand",
    "source",
    "category",
    "price",
    "currency",
    "image_path",
    "status",
    "sha1",
    "phash",
}


def validate_catalog_record(record: dict, resolved_path: Path) -> tuple[bool, str | None]:
    missing = [field for field in REQUIRED_FIELDS if field not in record or record[field] in (None, "")]
    if missing:
        return False, f"missing fields: {', '.join(sorted(missing))}"

    if str(record.get("status")) != "active":
        return False, "status is not active"

    try:
        price = float(record["price"])
    except (TypeError, ValueError):
        return False, "invalid price"

    if price < 0:
        return False, "negative price"

    if not resolved_path.exists():
        return False, "image path does not exist"

    return True, None
