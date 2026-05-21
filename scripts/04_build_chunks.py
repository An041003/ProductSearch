from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from _pipeline_common import clean_text, ensure_dir, word_chunks


SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_id(value: Any) -> str:
    return SAFE_ID_RE.sub("_", str(value)).strip("._")


def as_float(value: Any) -> float | None:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except Exception:
        return None


def as_int(value: Any) -> int:
    try:
        if pd.isna(value):
            return 0
        return int(float(value))
    except Exception:
        return 0


def chunk_type_for_rating(rating: float | None) -> str:
    if rating is None:
        return "review_neutral"
    if rating >= 4:
        return "review_positive"
    if rating <= 2:
        return "review_negative"
    return "review_neutral"


def add_text_chunks(
    chunks: list[dict[str, Any]],
    product_id: str,
    chunk_type: str,
    text: str,
    source: str,
    metadata: dict[str, Any],
    chunk_size: int,
    chunk_overlap: int,
    counters: dict[str, int],
) -> None:
    for piece in word_chunks(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
        counters[chunk_type] += 1
        chunk_id = f"{safe_id(product_id)}_{chunk_type}_{counters[chunk_type]:04d}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "product_id": product_id,
                "chunk_type": chunk_type,
                "text": piece,
                "source": source,
                "metadata": metadata,
            }
        )


def review_sort_key(row: dict[str, Any]) -> tuple[int, int]:
    text = clean_text(row.get("review_text"))
    return as_int(row.get("helpful_vote")), len(text)


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def build_review_summary(product_reviews: list[dict[str, Any]]) -> str:
    if not product_reviews:
        return ""
    selected = sorted(product_reviews, key=review_sort_key, reverse=True)[:5]
    snippets = []
    for row in selected:
        rating = as_float(row.get("rating"))
        text = clean_text(row.get("review_text"))
        if text:
            prefix = f"{rating:g}-star review" if rating is not None else "Review"
            snippets.append(f"{prefix}: {text}")
    return " | ".join(snippets)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RAG product chunks from product metadata and reviews.")
    parser.add_argument("--products", default="data/processed/products_with_images.csv")
    parser.add_argument("--reviews", default="data/processed/reviews.csv")
    parser.add_argument("--output", default="data/processed/product_chunks.jsonl")
    parser.add_argument("--max-reviews-per-product", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--chunk-overlap", type=int, default=40)
    args = parser.parse_args()

    products = pd.read_csv(args.products).fillna("")
    reviews = pd.read_csv(args.reviews).fillna("")
    output_path = Path(args.output)
    ensure_dir(output_path.parent)

    reviews_by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in reviews.to_dict("records"):
        reviews_by_product[str(row.get("product_id"))].append(row)

    all_chunks: list[dict[str, Any]] = []
    chunk_type_counts: dict[str, int] = defaultdict(int)

    for product in products.to_dict("records"):
        product_id = str(product.get("product_id"))
        counters: dict[str, int] = defaultdict(int)
        base_meta = {
            "title": clean_text(product.get("title")),
            "brand": clean_text(product.get("brand")),
            "main_category": clean_text(product.get("main_category")),
            "average_rating": as_float(product.get("average_rating")),
            "rating_number": as_int(product.get("rating_number")),
        }

        for field_name, chunk_type in [
            ("description", "description"),
            ("features", "features"),
            ("details", "details"),
        ]:
            text = clean_text(product.get(field_name))
            if text:
                add_text_chunks(
                    all_chunks,
                    product_id,
                    chunk_type,
                    text,
                    "amazon_metadata",
                    dict(base_meta, field=field_name),
                    args.chunk_size,
                    args.chunk_overlap,
                    counters,
                )

        product_reviews = reviews_by_product.get(product_id, [])
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for review in product_reviews:
            grouped[chunk_type_for_rating(as_float(review.get("rating")))].append(review)

        selected_reviews: list[dict[str, Any]] = []
        for review_type in ("review_positive", "review_negative", "review_neutral"):
            sorted_reviews = sorted(grouped.get(review_type, []), key=review_sort_key, reverse=True)
            selected_reviews.extend(sorted_reviews[: max(1, args.max_reviews_per_product // 3)])

        if len(selected_reviews) < args.max_reviews_per_product:
            remaining = [row for row in product_reviews if row not in selected_reviews]
            remaining = sorted(remaining, key=review_sort_key, reverse=True)
            selected_reviews.extend(remaining[: args.max_reviews_per_product - len(selected_reviews)])

        for review in selected_reviews[: args.max_reviews_per_product]:
            rating = as_float(review.get("rating"))
            review_type = chunk_type_for_rating(rating)
            title = clean_text(review.get("review_title"))
            text = clean_text(review.get("review_text"))
            review_text = f"{title}. {text}" if title else text
            if not review_text:
                continue
            metadata = {
                "review_id": clean_text(review.get("review_id")),
                "rating": rating,
                "helpful_vote": as_int(review.get("helpful_vote")),
                "verified_purchase": bool_value(review.get("verified_purchase")),
            }
            add_text_chunks(
                all_chunks,
                product_id,
                review_type,
                review_text,
                "amazon_review",
                metadata,
                args.chunk_size,
                args.chunk_overlap,
                counters,
            )

        summary = build_review_summary(selected_reviews)
        if summary:
            add_text_chunks(
                all_chunks,
                product_id,
                "review_summary",
                summary,
                "amazon_review",
                dict(base_meta, review_count=len(product_reviews)),
                args.chunk_size,
                args.chunk_overlap,
                counters,
            )

    with output_path.open("w", encoding="utf-8") as handle:
        for chunk in all_chunks:
            chunk_type_counts[chunk["chunk_type"]] += 1
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print("Product chunk build completed.")
    print(f"Products processed: {len(products)}")
    print(f"Chunks written: {len(all_chunks)} -> {output_path}")
    for chunk_type, count in sorted(chunk_type_counts.items()):
        print(f"  {chunk_type}: {count}")


if __name__ == "__main__":
    main()
