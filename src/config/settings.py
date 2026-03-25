from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "output" / "retrieval"
DEFAULT_DATA_DIR = DEFAULT_OUTPUT_DIR / "data"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "output" / "data" / "manifests" / "catalog_clean.jsonl"
DEFAULT_RAW_CATALOG_ROOT = REPO_ROOT / "data" / "raw_catalog"
DEFAULT_REFERENCE_IMAGES_DIR = REPO_ROOT / "data" / "reference_images"
DEFAULT_REFERENCE_MANIFEST_PATH = REPO_ROOT / "data" / "reference_manifest.json"


def _env_path(name: str, default: str) -> Path:
    return Path(os.getenv(name, default)).expanduser()


def _env_origins(name: str, default: str) -> tuple[str, ...]:
    raw = os.getenv(name, default)
    return tuple(origin.strip() for origin in raw.split(",") if origin.strip())


@dataclass(frozen=True)
class StartupValidationResult:
    artifacts_found: int
    artifacts_total: int
    missing_paths: tuple[str, ...]


@dataclass(frozen=True)
class Settings:
    catalog_manifest_path: Path = _env_path("CATALOG_MANIFEST_PATH", str(DEFAULT_MANIFEST_PATH))
    raw_catalog_root: Path = _env_path("RAW_CATALOG_ROOT", str(DEFAULT_RAW_CATALOG_ROOT))
    output_dir: Path = _env_path("OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR))
    sqlite_path: Path = _env_path("SQLITE_PATH", str(DEFAULT_DATA_DIR / "catalog_retrieval.sqlite3"))
    faiss_index_path: Path = _env_path("FAISS_INDEX_PATH", str(DEFAULT_DATA_DIR / "catalog.faiss"))
    id_map_path: Path = _env_path("ID_MAP_PATH", str(DEFAULT_DATA_DIR / "id_map.json"))
    build_meta_path: Path = _env_path("BUILD_META_PATH", str(DEFAULT_DATA_DIR / "build_meta.json"))
    embeddings_cache_path: Path = _env_path("EMBEDDINGS_CACHE_PATH", str(DEFAULT_DATA_DIR / "catalog_embeddings.parquet"))
    app_reference_images_dir: Path = _env_path("APP_REFERENCE_IMAGES_DIR", str(DEFAULT_REFERENCE_IMAGES_DIR))
    app_reference_manifest_path: Path = _env_path("APP_REFERENCE_MANIFEST_PATH", str(DEFAULT_REFERENCE_MANIFEST_PATH))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "torchvision/efficientnet_b0")
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cpu")
    batch_size: int = int(os.getenv("BATCH_SIZE", "16"))
    near_duplicate_threshold: int = int(os.getenv("NEAR_DUPLICATE_THRESHOLD", "6"))
    cors_allow_origins: tuple[str, ...] = _env_origins(
        "CORS_ALLOW_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173,https://my-wardrobe-app-gamma.vercel.app",
    )
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("PORT", os.getenv("API_PORT", "8000")))
    max_catalog_items: int = int(os.getenv("MAX_CATALOG_ITEMS", "0"))

    @property
    def data_dir(self) -> Path:
        return self.output_dir / "data"

    @property
    def logs_dir(self) -> Path:
        return self.output_dir / "logs"

    @property
    def reports_dir(self) -> Path:
        return self.output_dir / "reports"

    def ensure_dirs(self) -> None:
        try:
            for directory in [self.output_dir, self.data_dir, self.logs_dir, self.reports_dir]:
                directory.mkdir(parents=True, exist_ok=True)
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            self.faiss_index_path.parent.mkdir(parents=True, exist_ok=True)
            self.id_map_path.parent.mkdir(parents=True, exist_ok=True)
            self.build_meta_path.parent.mkdir(parents=True, exist_ok=True)
            self.embeddings_cache_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise RuntimeError(
                "Failed to prepare runtime directories from environment configuration. "
                f"Check OUTPUT_DIR/SQLITE_PATH/FAISS_INDEX_PATH/ID_MAP_PATH/BUILD_META_PATH. Original error: {error}"
            ) from error

    def validate_runtime_paths(self) -> StartupValidationResult:
        required_paths = (
            ("SQLITE_PATH", self.sqlite_path),
            ("FAISS_INDEX_PATH", self.faiss_index_path),
            ("ID_MAP_PATH", self.id_map_path),
            ("BUILD_META_PATH", self.build_meta_path),
        )
        reference_source = (
            ("APP_REFERENCE_IMAGES_DIR", self.app_reference_images_dir)
            if self.app_reference_images_dir.exists()
            else ("APP_REFERENCE_MANIFEST_PATH", self.app_reference_manifest_path)
        )

        missing = [
            f"{name}={path}"
            for name, path in (*required_paths, reference_source)
            if not path.exists()
        ]
        total = len(required_paths) + 1
        found = total - len(missing)
        return StartupValidationResult(
            artifacts_found=found,
            artifacts_total=total,
            missing_paths=tuple(missing),
        )

    def assert_runtime_ready(self) -> StartupValidationResult:
        result = self.validate_runtime_paths()
        if result.missing_paths:
            missing_block = "; ".join(result.missing_paths)
            raise RuntimeError(
                "Startup validation failed. Missing required runtime paths: "
                f"{missing_block}. Set the corresponding environment variables before starting the service."
            )
        return result


def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
