from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wardrobe_catalog_pipeline.config import DEFAULT_OUTPUT_ROOT, DEFAULT_PHASH_THRESHOLD, ensure_output_dirs
from wardrobe_catalog_pipeline.dedupe import dedupe_manifest
from wardrobe_catalog_pipeline.logging_utils import configure_logging
from wardrobe_catalog_pipeline.manifest_io import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deduplicate catalog manifest.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--phash-threshold", type=int, default=DEFAULT_PHASH_THRESHOLD)
    parser.add_argument("--no-move-duplicates", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ensure_output_dirs(args.output_root)
    configure_logging(paths.logs_dir, "dedupe_catalog", verbose=args.verbose)

    master_rows = read_jsonl(paths.master_manifest)
    _, stats = dedupe_manifest(
        master_rows=master_rows,
        clean_manifest_path=paths.clean_manifest,
        duplicates_report_path=paths.duplicates_report,
        duplicates_exact_dir=paths.duplicates_exact_dir,
        duplicates_near_dir=paths.duplicates_near_dir,
        phash_threshold=args.phash_threshold,
        move_duplicates=not args.no_move_duplicates,
    )

    print("\n[dedupe_catalog]")
    print(f"master_rows: {stats['master_rows']}")
    print(f"clean_rows: {stats['clean_rows']}")
    print(f"exact_duplicates: {stats['exact_duplicates']}")
    print(f"near_duplicates: {stats['near_duplicates']}")
    print(f"clean_manifest: {paths.clean_manifest.resolve()}")
    print(f"duplicates_report: {paths.duplicates_report.resolve()}")


if __name__ == "__main__":
    main()
