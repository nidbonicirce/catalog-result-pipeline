from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.catalog.validate_catalog import validate_catalog_record
from src.config.settings import Settings
from src.utils.image_io import resolve_image_path


@dataclass
class CatalogLoadResult:
    records: list[dict]
    invalid_rows: list[dict]


def _derive_title(item_id: str, file_name: str) -> str:
    base = file_name.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").strip()
    return base or item_id.replace("-", " ")


def _derive_brand(title: str) -> str:
    first_token = title.split(" ", 1)[0].strip()
    return first_token[:80] if first_token else "ASOS"


def _derive_category(title: str) -> str:
    lowered = title.lower()
    category_keywords = {
        "shoes": ["shoe", "sneaker", "loafer", "boot", "heel", "trainer", "sandals"],
        "bottom": ["jean", "trouser", "pants", "short", "skirt", "legging", "jogger"],
        "outerwear": ["coat", "jacket", "blazer", "cardigan", "parka", "puffer"],
        "bag": ["bag", "tote", "backpack", "pouch"],
        "accessory": ["cap", "hat", "scarf", "belt", "watch", "sock", "glove", "sunglasses"],
        "top": ["shirt", "tee", "t-shirt", "hoodie", "sweater", "jumper", "top", "polo", "blouse"],
    }
    for category, keywords in category_keywords.items():
        if any(keyword in lowered for keyword in keywords):
            return category
    return "top"


def _derive_product_url(title: str) -> str:
    query = "+".join(title.split())
    return f"https://www.asos.com/search/?q={query}"


def _normalize_record(raw_record: dict, settings: Settings) -> dict:
    image_path = resolve_image_path(raw_record["image_path"], settings.raw_catalog_root)
    title = str(raw_record.get("title") or _derive_title(str(raw_record["item_id"]), str(raw_record["file_name"])))
    brand = str(raw_record.get("brand") or _derive_brand(title))
    category = str(raw_record.get("category") or _derive_category(title))
    price = raw_record.get("price")
    if price in (None, ""):
        price = 3990

    return {
        "item_id": str(raw_record["item_id"]),
        "title": title,
        "brand": brand,
        "source": str(raw_record.get("source") or "asos").upper(),
        "category": category,
        "price": float(price),
        "currency": str(raw_record.get("currency") or "RUB"),
        "image_path": str(image_path),
        "product_url": str(raw_record.get("product_url") or _derive_product_url(title)),
        "width": int(raw_record.get("width") or 0),
        "height": int(raw_record.get("height") or 0),
        "sha1": str(raw_record.get("sha1") or ""),
        "phash": str(raw_record.get("phash") or ""),
        "parent_folder": str(raw_record.get("parent_folder") or image_path.parent.name),
        "status": str(raw_record.get("status") or "active"),
        "file_name": str(raw_record.get("file_name") or image_path.name),
    }


def load_catalog(settings: Settings) -> CatalogLoadResult:
    records: list[dict] = []
    invalid_rows: list[dict] = []

    with settings.catalog_manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            raw_record = json.loads(line)
            normalized = _normalize_record(raw_record, settings)
            resolved_path = Path(normalized["image_path"])
            is_valid, error = validate_catalog_record(normalized, resolved_path)

            if not is_valid:
                invalid_rows.append(
                    {
                        "line_number": line_number,
                        "item_id": normalized.get("item_id", ""),
                        "image_path": str(resolved_path),
                        "error": error or "invalid row",
                    }
                )
                continue

            records.append(normalized)

    if settings.max_catalog_items > 0:
        records = records[: settings.max_catalog_items]

    return CatalogLoadResult(records=records, invalid_rows=invalid_rows)
