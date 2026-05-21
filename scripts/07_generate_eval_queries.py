from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

from _pipeline_common import clean_text, read_jsonl


QUERY_COLUMNS = [
    "query_id",
    "query",
    "query_type",
    "expected_product_id",
    "expected_category",
    "constraints",
    "expected_chunk_type",
]


def short_title(title: str, max_words: int = 8) -> str:
    words = clean_text(title).split()
    return " ".join(words[:max_words])


def add_query(rows: list[dict], query: dict) -> None:
    query["query_id"] = f"Q{len(rows) + 1:03d}"
    rows.append({column: query.get(column, "") for column in QUERY_COLUMNS})


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate retrieval evaluation queries from products and chunks.")
    parser.add_argument("--products", default="data/processed/products_with_images.csv")
    parser.add_argument("--chunks", default="data/processed/product_chunks.jsonl")
    parser.add_argument("--output", default="data/processed/eval_queries.csv")
    parser.add_argument("--num-queries", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    products = pd.read_csv(args.products).fillna("")
    chunks = list(read_jsonl(args.chunks))
    chunks_by_product: dict[str, list[dict]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_product[str(chunk.get("product_id"))].append(chunk)

    product_rows = products.to_dict("records")
    random.shuffle(product_rows)
    queries: list[dict] = []

    for product in product_rows:
        if len(queries) >= args.num_queries:
            break
        pid = str(product.get("product_id"))
        title = short_title(str(product.get("title")))
        category = clean_text(product.get("main_category")) or "All Beauty"
        brand = clean_text(product.get("brand"))
        price = product.get("price")
        rating = product.get("average_rating")
        product_chunks = chunks_by_product.get(pid, [])
        chunk_types = {chunk.get("chunk_type") for chunk in product_chunks}

        if title and len(queries) < args.num_queries:
            add_query(
                queries,
                {
                    "query": f"{title} beauty product",
                    "query_type": "semantic_product_search",
                    "expected_product_id": pid,
                    "expected_category": category,
                    "constraints": "",
                    "expected_chunk_type": "description" if "description" in chunk_types else "",
                },
            )

        if brand and len(queries) < args.num_queries:
            constraints = {"brand": brand}
            add_query(
                queries,
                {
                    "query": f"beauty product from {brand}",
                    "query_type": "metadata_constrained_search",
                    "expected_product_id": pid,
                    "expected_category": category,
                    "constraints": json.dumps(constraints, ensure_ascii=False),
                    "expected_chunk_type": "features" if "features" in chunk_types else "",
                },
            )

        if str(price).strip() and len(queries) < args.num_queries:
            try:
                max_price = round(float(price) + 1, 2)
                constraints = {"price_max": max_price}
                add_query(
                    queries,
                    {
                        "query": f"{title} under {max_price:g} dollars",
                        "query_type": "metadata_constrained_search",
                        "expected_product_id": pid,
                        "expected_category": category,
                        "constraints": json.dumps(constraints, ensure_ascii=False),
                        "expected_chunk_type": "",
                    },
                )
            except ValueError:
                pass

        review_chunk = next(
            (chunk for chunk in product_chunks if chunk.get("chunk_type") in {"review_positive", "review_negative"}),
            None,
        )
        if review_chunk and len(queries) < args.num_queries:
            expected_type = str(review_chunk.get("chunk_type"))
            sentiment = "positive reviews" if expected_type == "review_positive" else "negative reviews"
            constraints = {}
            try:
                if str(rating).strip():
                    constraints["min_rating"] = min(4.0, float(rating))
            except ValueError:
                pass
            add_query(
                queries,
                {
                    "query": f"{title} with {sentiment}",
                    "query_type": "review_evidence_search",
                    "expected_product_id": pid,
                    "expected_category": category,
                    "constraints": json.dumps(constraints, ensure_ascii=False) if constraints else "",
                    "expected_chunk_type": expected_type,
                },
            )

        if clean_text(product.get("image_path")) and len(queries) < args.num_queries:
            add_query(
                queries,
                {
                    "query": f"visually similar to {title}",
                    "query_type": "image_similar_search",
                    "expected_product_id": pid,
                    "expected_category": category,
                    "constraints": "",
                    "expected_chunk_type": "",
                },
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(queries, columns=QUERY_COLUMNS).head(args.num_queries).to_csv(output_path, index=False)

    print("Evaluation query generation completed.")
    print(f"Queries written: {min(len(queries), args.num_queries)} -> {output_path}")
    print(f"Products sampled: {len(products)}")


if __name__ == "__main__":
    main()
