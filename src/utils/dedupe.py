from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import imagehash


@dataclass(frozen=True)
class PostprocessStats:
    raw_top_k_count: int
    removed_exact_duplicates: int
    removed_near_duplicates: int
    removed_by_brand_cap: int
    removed_by_category_cap: int
    final_returned_count: int


def phash_distance(left: str, right: str) -> int:
    return imagehash.hex_to_hash(left) - imagehash.hex_to_hash(right)


def rerank_and_filter_results(
    rows: list[dict],
    *,
    limit: int,
    phash_distance_threshold: int = 5,
    max_per_brand: int = 3,
    max_per_category: int = 4,
) -> tuple[list[dict], PostprocessStats]:
    if not rows:
        return (
            [],
            PostprocessStats(
                raw_top_k_count=0,
                removed_exact_duplicates=0,
                removed_near_duplicates=0,
                removed_by_brand_cap=0,
                removed_by_category_cap=0,
                final_returned_count=0,
            ),
        )

    exact_removed = 0
    near_removed = 0
    brand_removed = 0
    category_removed = 0

    unique_by_sha1: list[dict] = []
    seen_sha1: set[str] = set()

    for row in rows:
        sha1_value = str(row.get("sha1") or "")
        if sha1_value and sha1_value in seen_sha1:
            exact_removed += 1
            continue
        if sha1_value:
            seen_sha1.add(sha1_value)
        unique_by_sha1.append(row)

    near_filtered: list[dict] = []
    seen_phashes: list[str] = []
    for row in unique_by_sha1:
        phash_value = str(row.get("phash") or "")
        if phash_value and any(
            phash_distance(phash_value, existing_phash) <= phash_distance_threshold
            for existing_phash in seen_phashes
        ):
            near_removed += 1
            continue
        if phash_value:
            seen_phashes.append(phash_value)
        near_filtered.append(row)

    ranked_pool = sorted(near_filtered, key=lambda row: float(row.get("score") or 0), reverse=True)
    selected: list[dict] = []
    brand_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()

    while ranked_pool and len(selected) < limit:
        best_index = 0
        best_adjusted_score = float("-inf")

        for index, row in enumerate(ranked_pool):
            brand = str(row.get("brand") or "")
            category = str(row.get("category") or "")
            base_score = float(row.get("score") or 0.0)

            if brand and brand_counts[brand] >= max_per_brand:
                continue
            if category and category_counts[category] >= max_per_category:
                continue

            adjusted_score = (
                base_score
                - brand_counts[brand] * 0.035
                - category_counts[category] * 0.025
            )

            if adjusted_score > best_adjusted_score:
                best_adjusted_score = adjusted_score
                best_index = index

        chosen = ranked_pool.pop(best_index)
        brand = str(chosen.get("brand") or "")
        category = str(chosen.get("category") or "")

        if brand and brand_counts[brand] >= max_per_brand:
            brand_removed += 1
            continue
        if category and category_counts[category] >= max_per_category:
            category_removed += 1
            continue

        selected.append(chosen)
        if brand:
            brand_counts[brand] += 1
        if category:
            category_counts[category] += 1

    return (
        selected,
        PostprocessStats(
            raw_top_k_count=len(rows),
            removed_exact_duplicates=exact_removed,
            removed_near_duplicates=near_removed,
            removed_by_brand_cap=brand_removed,
            removed_by_category_cap=category_removed,
            final_returned_count=len(selected),
        ),
    )
