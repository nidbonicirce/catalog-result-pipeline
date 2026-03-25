from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import pandas as pd

from wardrobe_catalog_pipeline.manifest_io import write_jsonl
from wardrobe_catalog_pipeline.scan import safe_move_file

logger = logging.getLogger(__name__)


def _phash_distance(left: str | None, right: str | None) -> int:
    if not left or not right:
        return 64
    return bin(int(left, 16) ^ int(right, 16)).count("1")


def _canonical_sort_key(row: dict) -> tuple[int, int, int, str]:
    area = int(row.get("width") or 0) * int(row.get("height") or 0)
    size = int(row.get("file_size") or 0)
    path_pref = -len(str(row.get("image_path") or ""))
    return (area, size, path_pref, str(row.get("image_path") or ""))


def _choose_canonical(rows: Iterable[dict]) -> dict:
    return max(rows, key=_canonical_sort_key)


def dedupe_manifest(
    master_rows: list[dict],
    clean_manifest_path: Path,
    duplicates_report_path: Path,
    duplicates_exact_dir: Path,
    duplicates_near_dir: Path,
    phash_threshold: int = 6,
    move_duplicates: bool = True,
) -> tuple[list[dict], dict[str, int]]:
    active_rows = [row.copy() for row in master_rows if row.get("status") == "active"]
    exact_groups: dict[str, list[dict]] = {}
    for row in active_rows:
        exact_groups.setdefault(str(row["sha1"]), []).append(row)

    canonical_rows: list[dict] = []
    duplicates_report: list[dict] = []

    for rows in exact_groups.values():
        canonical = _choose_canonical(rows)
        canonical["dedupe_status"] = "master"
        canonical_rows.append(canonical)
        for row in rows:
            if row["item_id"] == canonical["item_id"]:
                continue
            moved_to = None
            if move_duplicates:
                moved_to = safe_move_file(Path(row["image_path"]), duplicates_exact_dir)
            duplicates_report.append(
                {
                    "duplicate_type": "exact",
                    "master_item_id": canonical["item_id"],
                    "duplicate_item_id": row["item_id"],
                    "master_path": canonical["image_path"],
                    "duplicate_path": row["image_path"],
                    "moved_to": str(moved_to.resolve()) if moved_to else "",
                    "sha1": row["sha1"],
                    "phash": row["phash"],
                    "phash_distance": 0,
                }
            )

    canonical_rows.sort(key=_canonical_sort_key, reverse=True)
    near_duplicate_ids: set[str] = set()
    clean_rows: list[dict] = []

    for row in canonical_rows:
        if row["item_id"] in near_duplicate_ids:
            continue
        clean_rows.append(row)
        for other in canonical_rows:
            if other["item_id"] == row["item_id"] or other["item_id"] in near_duplicate_ids:
                continue
            distance = _phash_distance(str(row.get("phash")), str(other.get("phash")))
            if distance <= phash_threshold:
                near_duplicate_ids.add(str(other["item_id"]))
                moved_to = None
                if move_duplicates:
                    moved_to = safe_move_file(Path(other["image_path"]), duplicates_near_dir)
                duplicates_report.append(
                    {
                        "duplicate_type": "near",
                        "master_item_id": row["item_id"],
                        "duplicate_item_id": other["item_id"],
                        "master_path": row["image_path"],
                        "duplicate_path": other["image_path"],
                        "moved_to": str(moved_to.resolve()) if moved_to else "",
                        "sha1": other["sha1"],
                        "phash": other["phash"],
                        "phash_distance": distance,
                    }
                )

    pd.DataFrame(duplicates_report).to_csv(duplicates_report_path, index=False)
    write_jsonl(clean_manifest_path, clean_rows)

    return clean_rows, {
        "master_rows": len(master_rows),
        "clean_rows": len(clean_rows),
        "exact_duplicates": sum(1 for row in duplicates_report if row["duplicate_type"] == "exact"),
        "near_duplicates": sum(1 for row in duplicates_report if row["duplicate_type"] == "near"),
        "phash_threshold": phash_threshold,
    }
