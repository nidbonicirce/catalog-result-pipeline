from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wardrobe_catalog_pipeline.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OUTPUT_ROOT,
    ensure_output_dirs,
)
from wardrobe_catalog_pipeline.embeddings import embed_catalog
from wardrobe_catalog_pipeline.logging_utils import configure_logging
from wardrobe_catalog_pipeline.manifest_io import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate embeddings for cleaned catalog.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ensure_output_dirs(args.output_root)
    configure_logging(paths.logs_dir, "embed_catalog", verbose=args.verbose)

    clean_rows = read_jsonl(paths.clean_manifest)
    stats = embed_catalog(
        clean_rows=clean_rows,
        clean_manifest_path=paths.clean_manifest,
        retrieval_manifest_path=paths.retrieval_manifest,
        embeddings_parquet_path=paths.embeddings_parquet,
        batch_size=args.batch_size,
        device=args.device,
        model_name=args.embedding_model,
    )

    print("\n[embed_catalog]")
    print(f"embedded: {stats['embedded']}")
    print(f"embedding_model: {stats['embedding_model']}")
    print(f"embedding_dim: {stats['embedding_dim']}")
    print(f"embeddings: {paths.embeddings_parquet.resolve()}")
    print(f"retrieval_manifest: {paths.retrieval_manifest.resolve()}")


if __name__ == "__main__":
    main()
