from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_SOURCE_ROOT = Path(r"D:\Project\catalog_result")
DEFAULT_OUTPUT_ROOT = Path("output")
DEFAULT_SOURCE_NAME = "asos"
DEFAULT_PHASH_THRESHOLD = 6
DEFAULT_BATCH_SIZE = 16
DEFAULT_EMBEDDING_MODEL = "torchvision/efficientnet_b0"


@dataclass(frozen=True)
class PipelinePaths:
    root: Path

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def manifests_dir(self) -> Path:
        return self.data_dir / "manifests"

    @property
    def embeddings_dir(self) -> Path:
        return self.data_dir / "embeddings"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def duplicates_exact_dir(self) -> Path:
        return self.root / "duplicates" / "exact"

    @property
    def duplicates_near_dir(self) -> Path:
        return self.root / "duplicates" / "near"

    @property
    def rejected_broken_dir(self) -> Path:
        return self.root / "rejected" / "broken"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def master_manifest(self) -> Path:
        return self.manifests_dir / "catalog_master.jsonl"

    @property
    def clean_manifest(self) -> Path:
        return self.manifests_dir / "catalog_clean.jsonl"

    @property
    def retrieval_manifest(self) -> Path:
        return self.manifests_dir / "catalog_retrieval.jsonl"

    @property
    def embeddings_parquet(self) -> Path:
        return self.embeddings_dir / "catalog_embeddings.parquet"

    @property
    def broken_report(self) -> Path:
        return self.reports_dir / "broken_files.csv"

    @property
    def duplicates_report(self) -> Path:
        return self.reports_dir / "duplicates_report.csv"


def ensure_output_dirs(output_root: Path) -> PipelinePaths:
    paths = PipelinePaths(output_root)
    for directory in [
        paths.manifests_dir,
        paths.embeddings_dir,
        paths.reports_dir,
        paths.duplicates_exact_dir,
        paths.duplicates_near_dir,
        paths.rejected_broken_dir,
        paths.logs_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
    return paths
