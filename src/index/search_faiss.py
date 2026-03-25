from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


def load_index_and_map(faiss_index_path: Path, id_map_path: Path) -> tuple[faiss.Index, list[dict]]:
    index = faiss.read_index(str(faiss_index_path))
    id_map = json.loads(id_map_path.read_text(encoding="utf-8"))
    return index, id_map


def search_index(index: faiss.Index, query_vector: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    if query_vector.dtype != np.float32:
        query_vector = query_vector.astype(np.float32)
    faiss.normalize_L2(query_vector)
    scores, indices = index.search(query_vector, top_k)
    return scores, indices
