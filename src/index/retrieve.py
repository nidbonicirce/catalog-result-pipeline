from __future__ import annotations

from pathlib import Path

from src.catalog.roles import normalize_role
from src.catalog.scoring import compute_candidate_scores
from src.embeddings.batch_embed_refs import batch_embed_reference_images
from src.index.search_faiss import search_index
from src.utils.dedupe import PostprocessStats, rerank_and_filter_results


def resolve_reference_paths(file_names: list[str], reference_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for file_name in file_names:
        file_path = reference_dir / file_name
        if not file_path.exists():
            raise FileNotFoundError(file_path)
        paths.append(file_path)
    return paths


def run_retrieval(
    *,
    selected_images: list[str],
    top_k: int,
    budget: float | None = None,
    budget_currency: str | None = None,
    reference_dir: Path,
    embedding_model: str,
    embedding_device: str,
    index,
    id_map: list[dict],
    item_map: dict[str, dict],
    near_duplicate_threshold: int,
) -> tuple[list[dict], PostprocessStats, int]:
    reference_paths = resolve_reference_paths(selected_images, reference_dir)
    query_vector, valid_paths = batch_embed_reference_images(
        reference_paths,
        model_name=embedding_model,
        device=embedding_device,
    )

    if query_vector is None:
        raise ValueError("No valid reference images to encode")

    scores, indices = search_index(index, query_vector, min(max(top_k * 5, 100), len(id_map)))

    ranked_rows: list[dict] = []
    for score, idx in zip(scores[0], indices[0], strict=True):
        if idx < 0 or idx >= len(id_map):
            continue

        item_id = str(id_map[idx]["item_id"])
        item = item_map.get(item_id)
        if not item:
            continue

        ranked_rows.append(
            {
                **item,
                "score": float(score),
                "itemId": item_id,
                "imageUrl": item["image_path"],
                "productUrl": item["product_url"],
                "normalizedRole": normalize_role(
                    category=item.get("category"),
                    title=item.get("title"),
                    brand=item.get("brand"),
                ),
            }
        )

    filtered_rows, stats = rerank_and_filter_results(
        ranked_rows,
        phash_distance_threshold=near_duplicate_threshold,
        limit=top_k,
        max_per_brand=max(2, min(4, top_k // 6 or 2)),
        max_per_category=max(3, min(5, top_k // 4 or 3)),
    )

    scored_rows = compute_candidate_scores(filtered_rows, budget=budget, budget_currency=budget_currency)

    return scored_rows, stats, len(valid_paths)
