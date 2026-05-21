from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import psycopg2
from psycopg2 import OperationalError
from dotenv import load_dotenv
from psycopg2.extras import Json, execute_values

from _pipeline_common import read_jsonl


CREATE_PRODUCTS_SQL = """
CREATE TABLE IF NOT EXISTS products (
    product_id VARCHAR PRIMARY KEY,
    title TEXT NOT NULL,
    main_category TEXT,
    category_path TEXT,
    brand TEXT,
    price NUMERIC,
    average_rating NUMERIC,
    rating_number INTEGER,
    image_url TEXT,
    image_path TEXT,
    description TEXT,
    features TEXT,
    details TEXT,
    source TEXT,
    created_at TIMESTAMP DEFAULT NOW()
);
"""

CREATE_CHUNKS_SQL = """
CREATE TABLE IF NOT EXISTS product_chunks (
    chunk_id VARCHAR PRIMARY KEY,
    product_id VARCHAR REFERENCES products(product_id) ON DELETE CASCADE,
    chunk_type VARCHAR,
    text TEXT NOT NULL,
    source TEXT,
    metadata JSONB,
    created_at TIMESTAMP DEFAULT NOW()
);
"""

CREATE_LOGS_SQL = """
CREATE TABLE IF NOT EXISTS search_logs (
    id SERIAL PRIMARY KEY,
    query TEXT,
    search_type VARCHAR,
    parsed_query JSONB,
    retrieved_product_ids JSONB,
    retrieved_chunk_ids JSONB,
    latency_ms INTEGER,
    created_at TIMESTAMP DEFAULT NOW()
);
"""

INDEX_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_products_category ON products(main_category);",
    "CREATE INDEX IF NOT EXISTS idx_products_brand ON products(brand);",
    "CREATE INDEX IF NOT EXISTS idx_products_price ON products(price);",
    "CREATE INDEX IF NOT EXISTS idx_products_rating ON products(average_rating);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_product_id ON product_chunks(product_id);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_type ON product_chunks(chunk_type);",
]


def db_config(args: argparse.Namespace) -> str | dict[str, Any]:
    load_dotenv()
    database_url = args.database_url or os.getenv("DATABASE_URL")
    if database_url:
        return database_url

    sslmode = args.sslmode or os.getenv("DB_SSLMODE")
    config: dict[str, Any] = {
        "host": args.host or os.getenv("DB_HOST", "localhost"),
        "port": int(args.port or os.getenv("DB_PORT", "5432")),
        "database": args.database or os.getenv("DB_NAME", "image_retrieval_db"),
        "user": args.user or os.getenv("DB_USER", "postgres"),
        "password": args.password or os.getenv("DB_PASSWORD", "postgres"),
        "connect_timeout": args.connect_timeout,
    }
    if sslmode:
        config["sslmode"] = sslmode
    return config


def describe_db_target(config: str | dict[str, Any]) -> str:
    if isinstance(config, str):
        parsed = urlparse(config)
        host = parsed.hostname or "unknown"
        database = parsed.path.lstrip("/") or "unknown"
        return f"{host}/{database} via DATABASE_URL"
    return {
        "host": config.get("host"),
        "port": config.get("port"),
        "database": config.get("database"),
        "sslmode": config.get("sslmode", "not set"),
    }.__repr__()


def connect_database(config: str | dict[str, Any]) -> Any:
    try:
        if isinstance(config, str):
            return psycopg2.connect(config)
        return psycopg2.connect(**config)
    except OperationalError as exc:
        message = str(exc)
        hint_lines = [
            "Could not connect to PostgreSQL.",
            f"Target: {describe_db_target(config)}",
        ]
        target_text = describe_db_target(config).lower()
        if "render.com" in target_text:
            hint_lines.extend(
                [
                    "Render tip: use the External Database URL when running locally.",
                    "Render tip: try adding DB_SSLMODE=require to .env or pass --sslmode require.",
                    "Render free databases may be suspended; open the Render dashboard and confirm it is running.",
                ]
            )
        hint_lines.append(f"Original psycopg2 error: {message}")
        raise RuntimeError("\n".join(hint_lines)) from exc


def none_if_nan(value: Any) -> Any:
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


def create_schema(cursor: Any, reset: bool) -> None:
    if reset:
        cursor.execute("DROP TABLE IF EXISTS search_logs CASCADE;")
        cursor.execute("DROP TABLE IF EXISTS product_chunks CASCADE;")
        cursor.execute("DROP TABLE IF EXISTS products CASCADE;")
    cursor.execute(CREATE_PRODUCTS_SQL)
    cursor.execute(CREATE_CHUNKS_SQL)
    cursor.execute(CREATE_LOGS_SQL)
    for statement in INDEX_SQL:
        cursor.execute(statement)


def import_products(cursor: Any, products_path: Path) -> int:
    products = pd.read_csv(products_path)
    rows = []
    for item in products.to_dict("records"):
        rows.append(
            tuple(
                none_if_nan(item.get(column))
                for column in [
                    "product_id",
                    "title",
                    "main_category",
                    "category_path",
                    "brand",
                    "price",
                    "average_rating",
                    "rating_number",
                    "image_url",
                    "image_path",
                    "description",
                    "features",
                    "details",
                    "source",
                ]
            )
        )

    sql = """
    INSERT INTO products (
        product_id, title, main_category, category_path, brand, price,
        average_rating, rating_number, image_url, image_path,
        description, features, details, source
    ) VALUES %s
    ON CONFLICT (product_id) DO UPDATE SET
        title = EXCLUDED.title,
        main_category = EXCLUDED.main_category,
        category_path = EXCLUDED.category_path,
        brand = EXCLUDED.brand,
        price = EXCLUDED.price,
        average_rating = EXCLUDED.average_rating,
        rating_number = EXCLUDED.rating_number,
        image_url = EXCLUDED.image_url,
        image_path = EXCLUDED.image_path,
        description = EXCLUDED.description,
        features = EXCLUDED.features,
        details = EXCLUDED.details,
        source = EXCLUDED.source;
    """
    execute_values(cursor, sql, rows)
    return len(rows)


def import_chunks(cursor: Any, chunks_path: Path) -> int:
    rows = []
    for chunk in read_jsonl(chunks_path):
        rows.append(
            (
                chunk.get("chunk_id"),
                chunk.get("product_id"),
                chunk.get("chunk_type"),
                chunk.get("text"),
                chunk.get("source"),
                Json(chunk.get("metadata") or {}),
            )
        )

    sql = """
    INSERT INTO product_chunks (
        chunk_id, product_id, chunk_type, text, source, metadata
    ) VALUES %s
    ON CONFLICT (chunk_id) DO UPDATE SET
        product_id = EXCLUDED.product_id,
        chunk_type = EXCLUDED.chunk_type,
        text = EXCLUDED.text,
        source = EXCLUDED.source,
        metadata = EXCLUDED.metadata;
    """
    execute_values(cursor, sql, rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create PostgreSQL tables and import products/chunks.")
    parser.add_argument("--products", default="data/processed/products_with_images.csv")
    parser.add_argument("--chunks", default="data/processed/product_chunks.jsonl")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--database-url", help="Full PostgreSQL URL. Overrides DB_* environment variables.")
    parser.add_argument("--host", help="PostgreSQL host. Overrides DB_HOST.")
    parser.add_argument("--port", type=int, help="PostgreSQL port. Overrides DB_PORT.")
    parser.add_argument("--database", help="PostgreSQL database. Overrides DB_NAME.")
    parser.add_argument("--user", help="PostgreSQL user. Overrides DB_USER.")
    parser.add_argument("--password", help="PostgreSQL password. Overrides DB_PASSWORD.")
    parser.add_argument("--sslmode", choices=["disable", "allow", "prefer", "require", "verify-ca", "verify-full"])
    parser.add_argument("--connect-timeout", type=int, default=15)
    args = parser.parse_args()

    products_path = Path(args.products)
    chunks_path = Path(args.chunks)
    if not products_path.exists():
        raise FileNotFoundError(products_path)
    if not chunks_path.exists():
        raise FileNotFoundError(chunks_path)

    config = db_config(args)
    print(f"Connecting to PostgreSQL target: {describe_db_target(config)}")
    conn = connect_database(config)
    try:
        with conn.cursor() as cursor:
            create_schema(cursor, reset=args.reset)
            product_count = import_products(cursor, products_path)
            chunk_count = import_chunks(cursor, chunks_path)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    print("Database import completed.")
    print(f"Products imported: {product_count}")
    print(f"Chunks imported: {chunk_count}")
    print(f"Reset schema: {args.reset}")


if __name__ == "__main__":
    main()
