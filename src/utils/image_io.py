from __future__ import annotations

from pathlib import Path

from PIL import Image, UnidentifiedImageError


def safe_open_image(path: Path) -> Image.Image | None:
    try:
        image = Image.open(path)
        image.load()
        return image
    except (FileNotFoundError, OSError, UnidentifiedImageError):
        return None


def resolve_image_path(raw_path: str | Path, raw_catalog_root: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return raw_catalog_root / path
