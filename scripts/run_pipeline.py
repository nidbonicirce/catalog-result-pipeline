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
    DEFAULT_PHASH_THRESHOLD,
    DEFAULT_SOURCE_ROOT,
    ensure_output_dirs,
)
from wardrobe_catalog_pipeline.dedupe import dedupe_manifest
from wardrobe_catalog_pipeline.embeddings import embed_catalog
from wardrobe_catalog_pipeline.logging_utils import configure_logging
from wardrobe_catalog_pipeline.scan import build_master_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full local image catalog pipeline.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source", default="asos")
    parser.add_argument("--phash-threshold", type=int, default=DEFAULT_PHASH_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--move-broken", action="store_true")
    parser.add_argument("--no-move-duplicates", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ensure_output_dirs(args.output_root)
    configure_logging(paths.logs_dir, "run_pipeline", verbose=args.verbose)

    master_rows, build_stats = build_master_manifest(
        source_root=args.source_root,
        manifest_path=paths.master_manifest,
        broken_report_path=paths.broken_report,
        rejected_broken_dir=paths.rejected_broken_dir,
        source_name=args.source,
        move_broken=args.move_broken,
    )
    clean_rows, dedupe_stats = dedupe_manifest(
        master_rows=master_rows,
        clean_manifest_path=paths.clean_manifest,
        duplicates_report_path=paths.duplicates_report,
        duplicates_exact_dir=paths.duplicates_exact_dir,
        duplicates_near_dir=paths.duplicates_near_dir,
        phash_threshold=args.phash_threshold,
        move_duplicates=not args.no_move_duplicates,
    )
    embed_stats = embed_catalog(
        clean_rows=clean_rows,
        clean_manifest_path=paths.clean_manifest,
        retrieval_manifest_path=paths.retrieval_manifest,
        embeddings_parquet_path=paths.embeddings_parquet,
        batch_size=args.batch_size,
        device=args.device,
        model_name=args.embedding_model,
    )

    print("\n[run_pipeline]")
    print(f"scanned: {build_stats['scanned']}")
    print(f"broken: {build_stats['broken']}")
    print(f"clean_rows: {dedupe_stats['clean_rows']}")
    print(f"exact_duplicates: {dedupe_stats['exact_duplicates']}")
    print(f"near_duplicates: {dedupe_stats['near_duplicates']}")
    print(f"embedded: {embed_stats['embedded']}")
    print(f"embedding_model: {embed_stats['embedding_model']}")
    print(f"master_manifest: {paths.master_manifest.resolve()}")
    print(f"clean_manifest: {paths.clean_manifest.resolve()}")
    print(f"retrieval_manifest: {paths.retrieval_manifest.resolve()}")
    print(f"embeddings: {paths.embeddings_parquet.resolve()}")


if __name__ == "__main__":
    main()
