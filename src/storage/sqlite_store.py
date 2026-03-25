from __future__ import annotations

import sqlite3
from pathlib import Path


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS catalog_items (
  item_id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  brand TEXT,
  source TEXT,
  category TEXT,
  price REAL,
  currency TEXT,
  image_path TEXT NOT NULL,
  product_url TEXT,
  width INTEGER,
  height INTEGER,
  sha1 TEXT,
  phash TEXT,
  parent_folder TEXT,
  embedding_id TEXT,
  embedding_model TEXT
);

CREATE INDEX IF NOT EXISTS idx_catalog_items_brand ON catalog_items(brand);
CREATE INDEX IF NOT EXISTS idx_catalog_items_category ON catalog_items(category);
CREATE INDEX IF NOT EXISTS idx_catalog_items_sha1 ON catalog_items(sha1);
CREATE INDEX IF NOT EXISTS idx_catalog_items_phash ON catalog_items(phash);
"""


def connect_sqlite(sqlite_path: Path) -> sqlite3.Connection:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(sqlite_path)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA_SQL)
    return connection


def upsert_catalog_items(connection: sqlite3.Connection, records: list[dict]) -> int:
    if not records:
        return 0

    connection.executemany(
        """
        INSERT INTO catalog_items (
          item_id, title, brand, source, category, price, currency,
          image_path, product_url, width, height, sha1, phash,
          parent_folder, embedding_id, embedding_model
        )
        VALUES (
          :item_id, :title, :brand, :source, :category, :price, :currency,
          :image_path, :product_url, :width, :height, :sha1, :phash,
          :parent_folder, :embedding_id, :embedding_model
        )
        ON CONFLICT(item_id) DO UPDATE SET
          title=excluded.title,
          brand=excluded.brand,
          source=excluded.source,
          category=excluded.category,
          price=excluded.price,
          currency=excluded.currency,
          image_path=excluded.image_path,
          product_url=excluded.product_url,
          width=excluded.width,
          height=excluded.height,
          sha1=excluded.sha1,
          phash=excluded.phash,
          parent_folder=excluded.parent_folder,
          embedding_id=excluded.embedding_id,
          embedding_model=excluded.embedding_model
        """,
        records,
    )
    connection.commit()
    return len(records)


def get_catalog_item_map(connection: sqlite3.Connection) -> dict[str, dict]:
    rows = connection.execute("SELECT * FROM catalog_items").fetchall()
    return {str(row["item_id"]): dict(row) for row in rows}
