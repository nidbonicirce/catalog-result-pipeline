from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from tqdm import tqdm
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from wardrobe_catalog_pipeline.config import DEFAULT_BATCH_SIZE, DEFAULT_EMBEDDING_MODEL
from wardrobe_catalog_pipeline.manifest_io import write_jsonl


@dataclass
class EmbeddingConfig:
    model_name: str = DEFAULT_EMBEDDING_MODEL
    batch_size: int = DEFAULT_BATCH_SIZE
    device: str = "cpu"


class TorchVisionEmbedder:
    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        weights = EfficientNet_B0_Weights.DEFAULT
        model = efficientnet_b0(weights=weights)
        model.classifier = torch.nn.Identity()
        model.eval()
        self.model = model.to(config.device)
        self.transforms = weights.transforms()

    def embed_paths(self, image_paths: list[Path]) -> np.ndarray:
        tensors: list[torch.Tensor] = []
        for path in image_paths:
            with Image.open(path) as image:
                tensors.append(self.transforms(image.convert("RGB")))
        batch = torch.stack(tensors).to(self.config.device)
        with torch.no_grad():
            outputs = self.model(batch)
            outputs = torch.nn.functional.normalize(outputs, dim=1)
        return outputs.cpu().numpy().astype(np.float32)


def _embedding_id(item_id: str, model_name: str, sha1_value: str) -> str:
    payload = f"{item_id}:{model_name}:{sha1_value}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def embed_catalog(
    clean_rows: list[dict],
    clean_manifest_path: Path,
    retrieval_manifest_path: Path,
    embeddings_parquet_path: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str = "cpu",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, int | str]:
    active_rows = [row.copy() for row in clean_rows if row.get("status") == "active"]
    if not active_rows:
        write_jsonl(clean_manifest_path, clean_rows)
        write_jsonl(retrieval_manifest_path, [])
        empty_table = pa.table(
            {
                "embedding_id": pa.array([], type=pa.string()),
                "item_id": pa.array([], type=pa.string()),
                "embedding_model": pa.array([], type=pa.string()),
                "image_path": pa.array([], type=pa.string()),
                "vector": pa.array([], type=pa.list_(pa.float32())),
            }
        )
        pq.write_table(empty_table, embeddings_parquet_path)
        return {"embedded": 0, "embedding_model": model_name, "embedding_dim": 0}

    embedder = TorchVisionEmbedder(EmbeddingConfig(model_name=model_name, batch_size=batch_size, device=device))
    vectors: list[list[float]] = []
    updated_rows: list[dict] = []
    retrieval_rows: list[dict] = []

    for start in tqdm(range(0, len(active_rows), batch_size), desc="Embedding catalog", unit="batch"):
        batch_rows = active_rows[start : start + batch_size]
        batch_paths = [Path(row["image_path"]) for row in batch_rows]
        batch_vectors = embedder.embed_paths(batch_paths)
        for row, vector in zip(batch_rows, batch_vectors, strict=True):
            row["embedding_id"] = _embedding_id(str(row["item_id"]), model_name, str(row["sha1"]))
            row["embedding_model"] = model_name
            updated_rows.append(row)
            vectors.append(vector.tolist())
            retrieval_rows.append(
                {
                    "item_id": row["item_id"],
                    "image_path": row["image_path"],
                    "width": row["width"],
                    "height": row["height"],
                    "embedding_id": row["embedding_id"],
                    "sha1": row["sha1"],
                    "phash": row["phash"],
                    "status": row["status"],
                }
            )

    updated_rows.sort(key=lambda row: str(row["item_id"]))
    retrieval_rows.sort(key=lambda row: str(row["item_id"]))
    write_jsonl(clean_manifest_path, updated_rows)
    write_jsonl(retrieval_manifest_path, retrieval_rows)

    embeddings_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "embedding_id": pa.array([row["embedding_id"] for row in updated_rows], type=pa.string()),
            "item_id": pa.array([row["item_id"] for row in updated_rows], type=pa.string()),
            "embedding_model": pa.array([row["embedding_model"] for row in updated_rows], type=pa.string()),
            "image_path": pa.array([row["image_path"] for row in updated_rows], type=pa.string()),
            "vector": pa.array(vectors, type=pa.list_(pa.float32())),
        }
    )
    pq.write_table(table, embeddings_parquet_path)

    return {
        "embedded": len(updated_rows),
        "embedding_model": model_name,
        "embedding_dim": len(vectors[0]) if vectors else 0,
    }
