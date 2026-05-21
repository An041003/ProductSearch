from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests

from _pipeline_common import clean_text, ensure_dir, first_image_url


DATASET_NAME = "McAuley-Lab/Amazon-Reviews-2023"
HF_RESOLVE_BASE = f"https://huggingface.co/datasets/{DATASET_NAME}/resolve/main"


def review_url(category: str) -> str:
    return f"{HF_RESOLVE_BASE}/raw/review_categories/{category}.jsonl"


def meta_url(category: str) -> str:
    return f"{HF_RESOLVE_BASE}/raw/meta_categories/meta_{category}.jsonl"


def stream_jsonl_url(url: str) -> Any:
    headers = {"User-Agent": "RAG-project-data-pipeline/1.0"}
    with requests.get(url, stream=True, timeout=(10, 60), headers=headers) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            yield json.loads(line)


def product_id(row: dict[str, Any]) -> str:
    return clean_text(row.get("parent_asin") or row.get("asin"))


def review_text(row: dict[str, Any]) -> str:
    return clean_text(row.get("text") or row.get("review_text"))


def review_score(row: dict[str, Any]) -> tuple[int, int, int]:
    verified = 1 if row.get("verified_purchase") else 0
    helpful = int(row.get("helpful_vote") or 0)
    length = len(review_text(row))
    return verified, helpful, length


def meta_score(row: dict[str, Any], review_count: int) -> tuple[int, int, int, int]:
    has_image = 1 if first_image_url(row.get("images") or row.get("image_url")) else 0
    has_rating = 1 if row.get("average_rating") not in (None, "") else 0
    rating_number = int(row.get("rating_number") or 0)
    return has_image, has_rating, min(rating_number, 10000), review_count


def load_review_candidates(
    category: str,
    max_products: int,
    max_reviews: int,
    min_reviews_per_product: int,
    scan_limit: int,
) -> dict[str, list[dict[str, Any]]]:
    review_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    scanned = 0

    for row in stream_jsonl_url(review_url(category)):
        scanned += 1
        pid = product_id(row)
        text = review_text(row)
        if not pid or not text:
            continue
        review_buckets[pid].append(dict(row))

        eligible = sum(1 for reviews in review_buckets.values() if len(reviews) >= min_reviews_per_product)
        if eligible >= max_products * 3 and sum(len(v) for v in review_buckets.values()) >= max_reviews * 2:
            break
        if scan_limit and scanned >= scan_limit:
            break

    return {
        pid: sorted(rows, key=review_score, reverse=True)
        for pid, rows in review_buckets.items()
        if len(rows) >= min_reviews_per_product
    }


def load_selected_meta(
    category: str,
    review_buckets: dict[str, list[dict[str, Any]]],
    max_products: int,
) -> list[dict[str, Any]]:
    wanted_ids = set(review_buckets)
    candidates: list[dict[str, Any]] = []

    for row in stream_jsonl_url(meta_url(category)):
        pid = product_id(row)
        if pid not in wanted_ids:
            continue
        title = clean_text(row.get("title"))
        if not title:
            continue
        candidate = dict(row)
        candidate["_selection_score"] = meta_score(candidate, len(review_buckets[pid]))
        candidates.append(candidate)

    candidates.sort(key=lambda row: row["_selection_score"], reverse=True)
    for row in candidates:
        row.pop("_selection_score", None)
    return candidates[:max_products]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a manageable Amazon Reviews 2023 subset.")
    parser.add_argument("--category", default="All_Beauty")
    parser.add_argument("--max-products", type=int, default=500)
    parser.add_argument("--max-reviews", type=int, default=3000)
    parser.add_argument("--min-reviews-per-product", type=int, default=3)
    parser.add_argument("--output-dir", default="data/raw/amazon_reviews_2023")
    parser.add_argument(
        "--scan-limit",
        type=int,
        default=250000,
        help="Maximum streamed review rows to inspect. Use 0 to scan until enough rows are found.",
    )
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    print(f"Loading review candidates for {args.category}...")
    print(f"Review source: {review_url(args.category)}")
    review_buckets = load_review_candidates(
        category=args.category,
        max_products=args.max_products,
        max_reviews=args.max_reviews,
        min_reviews_per_product=args.min_reviews_per_product,
        scan_limit=args.scan_limit,
    )
    if not review_buckets:
        raise RuntimeError("No eligible review buckets found. Try increasing --scan-limit.")

    print(f"Eligible products from reviews: {len(review_buckets)}")
    print("Loading matching metadata...")
    print(f"Metadata source: {meta_url(args.category)}")
    meta_rows = load_selected_meta(args.category, review_buckets, args.max_products)
    selected_ids = [product_id(row) for row in meta_rows]
    selected_id_set = set(selected_ids)

    review_rows: list[dict[str, Any]] = []
    for pid in selected_ids:
        for row in review_buckets[pid]:
            if len(review_rows) >= args.max_reviews:
                break
            review_rows.append(row)
        if len(review_rows) >= args.max_reviews:
            break

    meta_path = output_dir / "all_beauty_meta.jsonl"
    review_path = output_dir / "all_beauty_reviews.jsonl"
    write_jsonl(meta_path, meta_rows)
    write_jsonl(review_path, [row for row in review_rows if product_id(row) in selected_id_set])

    print("Amazon subset download completed.")
    print(f"Products saved: {len(meta_rows)} -> {meta_path}")
    print(f"Reviews saved: {len(review_rows)} -> {review_path}")
    print(f"Dataset source: {DATASET_NAME}")
    print(f"Category configs: raw_meta_{args.category}, raw_review_{args.category}")


if __name__ == "__main__":
    main()
