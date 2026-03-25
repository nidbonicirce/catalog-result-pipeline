from __future__ import annotations

import hashlib
import logging
import re
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from imagehash import phash
from tqdm import tqdm

from wardrobe_catalog_pipeline.config import DEFAULT_SOURCE_NAME, SUPPORTED_EXTENSIONS
from wardrobe_catalog_pipeline.manifest_io import write_jsonl

logger = logging.getLogger(__name__)


def sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_item_id(relative_path: Path) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", relative_path.stem.lower()).strip("-")
    suffix = hashlib.sha1(relative_path.as_posix().encode("utf-8")).hexdigest()[:10]
    return f"{base or 'item'}-{suffix}"


def safe_move_file(source_path: Path, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    candidate = target_dir / source_path.name
    counter = 1
    while candidate.exists():
        candidate = target_dir / f"{source_path.stem}_{counter}{source_path.suffix}"
        counter += 1
    shutil.move(str(source_path), str(candidate))
    return candidate


def build_master_manifest(
    source_root: Path,
    manifest_path: Path,
    broken_report_path: Path,
    rejected_broken_dir: Path,
    source_name: str = DEFAULT_SOURCE_NAME,
    move_broken: bool = False,
) -> tuple[list[dict], dict[str, int]]:
    source_root = source_root.resolve()
    image_paths = sorted(
        path
        for path in source_root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    records: list[dict] = []
    broken_rows: list[dict] = []

    for path in tqdm(image_paths, desc="Scanning images", unit="file"):
        relative_path = path.relative_to(source_root)
        record = {
            "item_id": build_item_id(relative_path),
            "file_name": path.name,
            "image_path": str(path.resolve()),
            "source": source_name,
            "status": "active",
            "width": None,
            "height": None,
            "sha1": None,
            "phash": None,
            "file_size": None,
            "extension": path.suffix.lower(),
            "parent_folder": path.parent.name,
        }

        try:
            record["file_size"] = path.stat().st_size
            record["sha1"] = sha1_file(path)
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                record["width"] = rgb.width
                record["height"] = rgb.height
                record["phash"] = str(phash(rgb))
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            logger.warning("Broken image: %s | %s", path, exc)
            record["status"] = "broken"
            broken_row = {
                "item_id": record["item_id"],
                "file_name": path.name,
                "image_path": str(path.resolve()),
                "reason": str(exc),
                "moved_to": "",
            }
            if move_broken:
                moved_to = safe_move_file(path, rejected_broken_dir)
                broken_row["moved_to"] = str(moved_to.resolve())
                record["image_path"] = str(moved_to.resolve())
            broken_rows.append(broken_row)

        records.append(record)

    write_jsonl(manifest_path, records)
    pd.DataFrame(broken_rows).to_csv(broken_report_path, index=False)

    return records, {
        "scanned": len(records),
        "active": sum(1 for row in records if row["status"] == "active"),
        "broken": sum(1 for row in records if row["status"] == "broken"),
    }
