from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.app import create_app
from src.catalog.load_catalog import load_catalog
from src.config.settings import get_settings


def _pick_reference_images(settings, count: int = 5) -> list[str]:
    manifest = json.loads(settings.app_reference_manifest_path.read_text(encoding="utf-8"))
    return [Path(entry["image"]).name for entry in manifest[:count]]


def main() -> int:
    settings = get_settings()
    catalog_result = load_catalog(settings)
    if not catalog_result.records:
        raise RuntimeError("Catalog manifest could not be loaded")

    if not settings.faiss_index_path.exists():
        raise RuntimeError(f"FAISS index is missing: {settings.faiss_index_path}")

    if not settings.sqlite_path.exists():
        raise RuntimeError(f"SQLite store is missing: {settings.sqlite_path}")

    client = TestClient(create_app())
    payload = {
        "selectedImages": _pick_reference_images(settings),
        "topK": 10,
    }
    response = client.post("/api/retrieval/by-taste", json=payload)
    response.raise_for_status()
    data = response.json()
    if not data.get("results"):
        raise RuntimeError("Smoke test returned no retrieval results")

    print(json.dumps({"query": data["query"], "resultCount": len(data["results"])}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
