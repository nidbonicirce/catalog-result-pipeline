from __future__ import annotations

from pathlib import Path

import numpy as np

from src.embeddings.image_encoder import EncoderConfig, ImageEncoder
from src.utils.image_io import safe_open_image


def batch_embed_reference_images(
    image_paths: list[Path],
    *,
    model_name: str,
    device: str,
) -> tuple[np.ndarray | None, list[Path]]:
    valid_paths: list[Path] = []

    for path in image_paths:
        if safe_open_image(path) is not None:
            valid_paths.append(path)

    if not valid_paths:
        return None, []

    encoder = ImageEncoder(EncoderConfig(model_name=model_name, device=device))
    vectors = encoder.encode_paths(valid_paths)
    mean_vector = vectors.mean(axis=0, keepdims=True)
    mean_vector /= np.linalg.norm(mean_vector, axis=1, keepdims=True) + 1e-12
    return mean_vector.astype(np.float32), valid_paths
