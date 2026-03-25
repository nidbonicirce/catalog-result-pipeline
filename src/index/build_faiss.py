from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


def build_faiss_index(embeddings_parquet_path: Path, faiss_index_path: Path, id_map_path: Path) -> dict[str, int]:
    frame = pd.read_parquet(embeddings_parquet_path)
    if frame.empty:
        raise ValueError("No embeddings available to build FAISS index")

    vectors = np.vstack(frame["vector"].tolist()).astype(np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    faiss_index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(faiss_index_path))

    id_map = [
        {
            "faiss_row": int(idx),
            "item_id": str(row["item_id"]),
            "embedding_id": str(row["embedding_id"]),
        }
        for idx, row in frame.iterrows()
    ]
    id_map_path.write_text(json.dumps(id_map, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "rows": len(id_map),
        "dim": int(vectors.shape[1]),
    }
