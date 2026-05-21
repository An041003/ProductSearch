"""Legacy JSON import helper.

The upgraded pipeline uses scripts/05_import_db.py. This file is kept only for
older product_metadata.json imports and reads credentials from the environment.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import psycopg2


DB_URL = os.getenv("DATABASE_URL")
JSON_FILE = Path(os.getenv("LEGACY_PRODUCT_METADATA", "product_metadata.json"))


def import_data() -> None:
    if not DB_URL:
        raise RuntimeError("DATABASE_URL is required for this legacy import helper.")
    if not JSON_FILE.exists():
        raise FileNotFoundError(JSON_FILE)

    conn = None
    cur = None
    try:
        print("Connecting to database...")
        conn = psycopg2.connect(DB_URL)
        cur = conn.cursor()

        cur.execute("SELECT MAX(id) FROM products;")
        row = cur.fetchone()
        current_max_id = row[0] if row and row[0] is not None else 0
        print(f"Current max product id: {current_max_id}")

        products: list[dict[str, Any]] = json.loads(JSON_FILE.read_text(encoding="utf-8"))
        remaining_products = products[current_max_id:]
        if not remaining_products:
            print("No new products to import.")
            return

        print(f"Importing {len(remaining_products)} legacy products...")
        for index, item in enumerate(remaining_products, start=current_max_id):
            clean_path = item.get("image_path", "").replace("./", "")
            new_id = index + 1
            cur.execute(
                """
                INSERT INTO products (
                    id, product_id, image_path, product_name, category, category_id,
                    description, price, currency, in_stock, rating, reviews_count
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    new_id,
                    item.get("product_id"),
                    clean_path,
                    item.get("product_name"),
                    item.get("category"),
                    item.get("category_id"),
                    item.get("description"),
                    item.get("price"),
                    item.get("currency"),
                    item.get("in_stock"),
                    item.get("rating"),
                    item.get("reviews_count"),
                ),
            )

        conn.commit()
        print(f"Imported {len(remaining_products)} products.")
    except Exception:
        if conn:
            conn.rollback()
        raise
    finally:
        if cur:
            cur.close()
        if conn:
            conn.close()


if __name__ == "__main__":
    import_data()
