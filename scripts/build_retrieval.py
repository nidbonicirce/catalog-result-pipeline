from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.catalog.load_catalog import load_catalog
from src.config.settings import get_settings
from src.embeddings.batch_embed_catalog import batch_embed_catalog
from src.index.build_faiss import build_faiss_index
from src.storage.sqlite_store import connect_sqlite, upsert_catalog_items
from src.utils.logging import setup_logger


def main() -> int:
    verbose = "--verbose" in sys.argv
    settings = get_settings()
    logger = setup_logger("build_retrieval", settings.logs_dir / "build_retrieval.log", verbose=verbose)

    logger.info("Loading catalog manifest from %s", settings.catalog_manifest_path)
    catalog_result = load_catalog(settings)
    logger.info("Valid records: %s | Invalid records: %s", len(catalog_result.records), len(catalog_result.invalid_rows))

    invalid_report = settings.reports_dir / "catalog_validation_failures.csv"
    pd.DataFrame(catalog_result.invalid_rows).to_csv(invalid_report, index=False)

    embedding_summary = batch_embed_catalog(
        catalog_result.records,
        model_name=settings.embedding_model,
        batch_size=settings.batch_size,
        device=settings.embedding_device,
        parquet_path=settings.embeddings_cache_path,
        invalid_report_path=settings.reports_dir / "embedding_failures.csv",
    )
    logger.info("Embedding summary: %s", embedding_summary)

    frame = pd.read_parquet(settings.embeddings_cache_path)
    source_map = {item["item_id"]: item for item in catalog_result.records}
    db_records = []

    for row in frame.to_dict(orient="records"):
        source_record = source_map.get(row["item_id"])
        if not source_record:
            continue
        db_records.append(
            {
                **source_record,
                "embedding_id": row["embedding_id"],
                "embedding_model": row["embedding_model"],
            }
        )

    connection = connect_sqlite(settings.sqlite_path)
    upserted = upsert_catalog_items(connection, db_records)
    connection.close()

    index_summary = build_faiss_index(
        settings.embeddings_cache_path,
        settings.faiss_index_path,
        settings.id_map_path,
    )
    logger.info("Index summary: %s", index_summary)

    build_meta = {
        "catalog_records": len(catalog_result.records),
        "invalid_records": len(catalog_result.invalid_rows),
        "embedded": int(embedding_summary["embedded"]),
        "embedding_failed": int(embedding_summary["failed"]),
        "sqlite_upserted": upserted,
        "index_rows": index_summary["rows"],
        "index_dim": index_summary["dim"],
        "embedding_model": settings.embedding_model,
    }
    settings.build_meta_path.write_text(json.dumps(build_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Build complete: %s", build_meta)
    print(json.dumps(build_meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
