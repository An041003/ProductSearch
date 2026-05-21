from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from _pipeline_common import clean_text, parse_maybe_json, read_jsonl


MODES = [
    "baseline_clip_faiss",
    "product_text_faiss",
    "hybrid_filter_vector",
    "hybrid_filter_vector_rerank",
    "chunk_rag_retrieval",
]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_constraints(value: Any) -> dict[str, Any]:
    parsed = parse_maybe_json(value)
    if isinstance(parsed, dict):
        return parsed
    text = clean_text(value)
    constraints: dict[str, Any] = {}
    if not text:
        return constraints
    for item in text.split(","):
        item = item.strip()
        if ">=" in item:
            key, raw = item.split(">=", 1)
            constraints[f"min_{key.strip()}"] = float(raw.strip())
        elif "<=" in item:
            key, raw = item.split("<=", 1)
            constraints[f"max_{key.strip()}"] = float(raw.strip())
        elif "=" in item:
            key, raw = item.split("=", 1)
            constraints[key.strip()] = raw.strip()
    return constraints


def product_text(row: dict[str, Any]) -> str:
    parts = [
        row.get("title"),
        row.get("main_category"),
        row.get("category_path"),
        row.get("brand"),
        row.get("description"),
        row.get("features"),
    ]
    return " | ".join(clean_text(part) for part in parts if clean_text(part))


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def satisfies_constraints(product: dict[str, Any] | None, constraints: dict[str, Any]) -> bool:
    if product is None:
        return False
    brand = clean_text(product.get("brand")).lower()
    category = clean_text(product.get("main_category")).lower()
    price = safe_float(product.get("price"), default=float("nan"))
    rating = safe_float(product.get("average_rating"), default=0.0)

    if constraints.get("brand") and clean_text(constraints["brand"]).lower() not in brand:
        return False
    if constraints.get("category") and clean_text(constraints["category"]).lower() not in category:
        return False
    if constraints.get("price_max") is not None and not (not math.isnan(price) and price <= float(constraints["price_max"])):
        return False
    if constraints.get("price_min") is not None and not (not math.isnan(price) and price >= float(constraints["price_min"])):
        return False
    min_rating = constraints.get("min_rating") or constraints.get("min_rating>")
    if min_rating is not None and rating < float(min_rating):
        return False
    return True


def search_index(index: faiss.Index, vector: np.ndarray, ids: list[str], top_k: int) -> list[tuple[str, float]]:
    if index.ntotal == 0:
        return []
    vector = np.asarray(vector, dtype="float32").reshape(1, -1)
    faiss.normalize_L2(vector)
    scores, positions = index.search(vector, min(top_k, index.ntotal))
    results = []
    for score, pos in zip(scores[0], positions[0]):
        if pos < 0 or pos >= len(ids):
            continue
        results.append((ids[pos], float(score)))
    return results


def reciprocal_rank(results: list[str], expected_id: str) -> float:
    for index, product_id in enumerate(results, start=1):
        if product_id == expected_id:
            return 1.0 / index
    return 0.0


def ndcg_at_k(results: list[str], expected_id: str, k: int) -> float:
    for index, product_id in enumerate(results[:k], start=1):
        if product_id == expected_id:
            return 1.0 / math.log2(index + 1)
    return 0.0


def unique_ranked(candidates: list[tuple[str, float]], top_k: int) -> list[tuple[str, float]]:
    best: dict[str, float] = {}
    for product_id, score in candidates:
        best[product_id] = max(score, best.get(product_id, float("-inf")))
    return sorted(best.items(), key=lambda item: item[1], reverse=True)[:top_k]


def evaluate_mode(
    mode: str,
    eval_rows: list[dict[str, Any]],
    products_by_id: dict[str, dict[str, Any]],
    text_model: SentenceTransformer,
    product_index: faiss.Index | None,
    product_ids: list[str],
    chunk_index: faiss.Index | None,
    chunk_ids: list[str],
    chunk_to_product: dict[str, str],
    image_index: faiss.Index | None,
    image_product_ids: list[str],
    top_k: int,
) -> dict[str, Any]:
    recall5 = []
    recall10 = []
    mrr = []
    ndcg10 = []
    constraint_matches = []
    category_matches = []
    latencies = []

    chunk_product_scores: dict[str, list[tuple[str, float]]] = {}

    for query in eval_rows:
        started = time.perf_counter()
        expected_id = str(query["expected_product_id"])
        expected_category = clean_text(query.get("expected_category")).lower()
        constraints = parse_constraints(query.get("constraints"))
        results: list[tuple[str, float]] = []

        if mode == "baseline_clip_faiss" and image_index is not None:
            if query.get("query_type") == "image_similar_search" and expected_id in image_product_ids:
                pos = image_product_ids.index(expected_id)
                vector = image_index.reconstruct(pos)
                results = search_index(image_index, vector, image_product_ids, top_k)

        elif mode in {"product_text_faiss", "hybrid_filter_vector", "hybrid_filter_vector_rerank"}:
            if product_index is not None:
                vector = text_model.encode([str(query["query"])], convert_to_numpy=True, normalize_embeddings=True)[0]
                candidates = search_index(product_index, vector, product_ids, max(top_k * 5, 50))
                if mode != "product_text_faiss" and constraints:
                    candidates = [
                        item for item in candidates if satisfies_constraints(products_by_id.get(item[0]), constraints)
                    ]
                if mode == "hybrid_filter_vector_rerank":
                    reranked = []
                    for product_id, semantic_score in candidates:
                        product = products_by_id.get(product_id, {})
                        metadata_score = 1.0 if satisfies_constraints(product, constraints) else 0.5
                        rating_score = min(safe_float(product.get("average_rating")) / 5.0, 1.0)
                        quality_score = 1.0 if clean_text(product.get("image_path")) else 0.0
                        price_score = 1.0
                        if constraints.get("price_max") or constraints.get("price_min"):
                            price_score = 1.0 if satisfies_constraints(product, constraints) else 0.0
                        final_score = (
                            0.40 * semantic_score
                            + 0.20 * metadata_score
                            + 0.15 * price_score
                            + 0.10 * rating_score
                            + 0.10 * 0.5
                            + 0.05 * quality_score
                        )
                        reranked.append((product_id, final_score))
                    candidates = reranked
                results = unique_ranked(candidates, top_k)

        elif mode == "chunk_rag_retrieval" and chunk_index is not None:
            cache_key = str(query["query"])
            if cache_key not in chunk_product_scores:
                vector = text_model.encode([cache_key], convert_to_numpy=True, normalize_embeddings=True)[0]
                chunk_hits = search_index(chunk_index, vector, chunk_ids, max(top_k * 10, 100))
                candidates = []
                for chunk_id, score in chunk_hits:
                    product_id = chunk_to_product.get(chunk_id)
                    if product_id:
                        candidates.append((product_id, score))
                chunk_product_scores[cache_key] = unique_ranked(candidates, max(top_k * 5, 50))
            candidates = chunk_product_scores[cache_key]
            if constraints:
                candidates = [item for item in candidates if satisfies_constraints(products_by_id.get(item[0]), constraints)]
            results = unique_ranked(candidates, top_k)

        latency_ms = (time.perf_counter() - started) * 1000
        latencies.append(latency_ms)

        ranked_ids = [product_id for product_id, _ in results]
        recall5.append(1.0 if expected_id in ranked_ids[:5] else 0.0)
        recall10.append(1.0 if expected_id in ranked_ids[:10] else 0.0)
        mrr.append(reciprocal_rank(ranked_ids, expected_id))
        ndcg10.append(ndcg_at_k(ranked_ids, expected_id, 10))

        top_product = products_by_id.get(ranked_ids[0]) if ranked_ids else None
        constraint_matches.append(1.0 if (not constraints or satisfies_constraints(top_product, constraints)) else 0.0)
        top_category = clean_text(top_product.get("main_category") if top_product else "").lower()
        category_matches.append(1.0 if expected_category and expected_category == top_category else 0.0)

    def avg(values: list[float]) -> float:
        return round(float(sum(values) / len(values)), 4) if values else 0.0

    return {
        "Recall@5": avg(recall5),
        "Recall@10": avg(recall10),
        "MRR": avg(mrr),
        "NDCG@10": avg(ndcg10),
        "Constraint Match Rate": avg(constraint_matches),
        "Category Accuracy": avg(category_matches),
        "Average Latency ms": round(float(sum(latencies) / len(latencies)), 2) if latencies else 0.0,
    }


def write_summary(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Retrieval Evaluation Summary",
        "",
        f"Queries: {report['query_count']}",
        "",
        "| Mode | Recall@5 | Recall@10 | MRR | NDCG@10 | Constraint Match | Category Accuracy | Avg Latency ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, metrics in report["modes"].items():
        lines.append(
            "| {mode} | {r5:.4f} | {r10:.4f} | {mrr:.4f} | {ndcg:.4f} | {cm:.4f} | {ca:.4f} | {lat:.2f} |".format(
                mode=mode,
                r5=metrics["Recall@5"],
                r10=metrics["Recall@10"],
                mrr=metrics["MRR"],
                ndcg=metrics["NDCG@10"],
                cm=metrics["Constraint Match Rate"],
                ca=metrics["Category Accuracy"],
                lat=metrics["Average Latency ms"],
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval modes using generated eval queries.")
    parser.add_argument("--eval", default="data/processed/eval_queries.csv")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", default="data/processed/evaluation_report.json")
    parser.add_argument("--products", default="data/processed/products_with_images.csv")
    parser.add_argument("--chunks", default="data/processed/product_chunks.jsonl")
    parser.add_argument("--index-dir", default="data/indexes")
    args = parser.parse_args()

    eval_rows = pd.read_csv(args.eval).fillna("").to_dict("records")
    products = pd.read_csv(args.products).fillna("")
    products_by_id = {str(row["product_id"]): row for row in products.to_dict("records")}
    chunks = list(read_jsonl(args.chunks))
    chunk_to_product = {str(chunk["chunk_id"]): str(chunk["product_id"]) for chunk in chunks}

    index_dir = Path(args.index_dir)
    product_map = load_json(index_dir / "product_id_map.json")
    chunk_map = load_json(index_dir / "chunk_id_map.json")
    text_model_name = product_map.get("text_embedding_model") or chunk_map.get("text_embedding_model")
    text_model = SentenceTransformer(text_model_name)

    product_index = faiss.read_index(str(index_dir / "product_text.faiss"))
    chunk_index = faiss.read_index(str(index_dir / "chunk_text.faiss"))
    image_index_path = index_dir / "image_clip.faiss"
    image_index = faiss.read_index(str(image_index_path)) if image_index_path.exists() else None

    report = {
        "query_count": len(eval_rows),
        "top_k": args.top_k,
        "modes": {},
    }
    for mode in MODES:
        report["modes"][mode] = evaluate_mode(
            mode=mode,
            eval_rows=eval_rows,
            products_by_id=products_by_id,
            text_model=text_model,
            product_index=product_index,
            product_ids=product_map.get("product_text", []),
            chunk_index=chunk_index,
            chunk_ids=chunk_map.get("chunk_text", []),
            chunk_to_product=chunk_to_product,
            image_index=image_index,
            image_product_ids=product_map.get("image_clip", []),
            top_k=args.top_k,
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path = output_path.with_name("evaluation_summary.md")
    write_summary(summary_path, report)

    print("Retrieval evaluation completed.")
    print(f"Queries evaluated: {len(eval_rows)}")
    print(f"Report: {output_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
