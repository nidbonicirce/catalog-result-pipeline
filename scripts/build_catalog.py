from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wardrobe_catalog_pipeline.config import DEFAULT_OUTPUT_ROOT, DEFAULT_SOURCE_ROOT, ensure_output_dirs
from wardrobe_catalog_pipeline.logging_utils import configure_logging
from wardrobe_catalog_pipeline.scan import build_master_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan local fashion catalog and build master manifest.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source", default="asos")
    parser.add_argument("--move-broken", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ensure_output_dirs(args.output_root)
    configure_logging(paths.logs_dir, "build_catalog", verbose=args.verbose)

    _, stats = build_master_manifest(
        source_root=args.source_root,
        manifest_path=paths.master_manifest,
        broken_report_path=paths.broken_report,
        rejected_broken_dir=paths.rejected_broken_dir,
        source_name=args.source,
        move_broken=args.move_broken,
    )

    print("\n[build_catalog]")
    print(f"scanned: {stats['scanned']}")
    print(f"active: {stats['active']}")
    print(f"broken: {stats['broken']}")
    print(f"manifest: {paths.master_manifest.resolve()}")
    print(f"broken_report: {paths.broken_report.resolve()}")


if __name__ == "__main__":
    main()
