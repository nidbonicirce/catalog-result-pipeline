from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.embeddings.image_encoder import EncoderConfig, ImageEncoder
from src.utils.image_io import safe_open_image


def build_embedding_id(item_id: str, model_name: str, sha1_value: str) -> str:
    payload = f"{item_id}:{model_name}:{sha1_value}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def batch_embed_catalog(
    records: list[dict],
    *,
    model_name: str,
    batch_size: int,
    device: str,
    parquet_path: Path,
    invalid_report_path: Path,
) -> dict[str, int | str]:
    encoder = ImageEncoder(EncoderConfig(model_name=model_name, device=device))
    valid_records: list[dict] = []
    failed_rows: list[dict] = []
    vectors: list[list[float]] = []

    for start in tqdm(range(0, len(records), batch_size), desc="Embedding catalog", unit="batch"):
        chunk = records[start : start + batch_size]
        batch_records: list[dict] = []
        batch_paths: list[Path] = []

        for record in chunk:
            image_path = Path(record["image_path"])
            if safe_open_image(image_path) is None:
                failed_rows.append(
                    {
                        "item_id": record["item_id"],
                        "image_path": str(image_path),
                        "error": "broken_or_unreadable_image",
                    }
                )
                continue
            batch_records.append(record)
            batch_paths.append(image_path)

        if not batch_paths:
            continue

        batch_vectors = encoder.encode_paths(batch_paths)
        for record, vector in zip(batch_records, batch_vectors, strict=True):
            enriched = record.copy()
            enriched["embedding_id"] = build_embedding_id(
                str(record["item_id"]),
                model_name,
                str(record["sha1"]),
            )
            enriched["embedding_model"] = model_name
            valid_records.append(enriched)
            vectors.append(vector.tolist())

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "embedding_id": record["embedding_id"],
                "item_id": record["item_id"],
                "embedding_model": record["embedding_model"],
                "image_path": record["image_path"],
                "vector": vector,
                "metadata_json": json.dumps(
                    {
                        "sha1": record["sha1"],
                        "phash": record["phash"],
                        "brand": record["brand"],
                        "category": record["category"],
                    },
                    ensure_ascii=False,
                ),
            }
            for record, vector in zip(valid_records, vectors, strict=True)
        ]
    ).to_parquet(parquet_path, index=False)

    pd.DataFrame(failed_rows).to_csv(invalid_report_path, index=False)

    return {
        "embedded": len(valid_records),
        "failed": len(failed_rows),
        "embedding_dim": len(vectors[0]) if vectors else 0,
        "embedding_model": model_name,
    }
