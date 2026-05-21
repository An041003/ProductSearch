from __future__ import annotations

import io
import json
import os
import re
import time
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import psycopg2
import torch
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from google import genai
from PIL import Image
from psycopg2.extras import Json, RealDictCursor
from psycopg2.pool import SimpleConnectionPool
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

import open_clip

load_dotenv()


def env_path(name: str, default: str) -> Path:
    return Path(os.getenv(name, default)).resolve()


DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "database": os.getenv("DB_NAME", "rag_product_search"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", "postgres"),
}

CONFIG = {
    "api_host": os.getenv("API_HOST", "0.0.0.0"),
    "api_port": int(os.getenv("API_PORT", "8000")),
    "data_dir": env_path("DATA_DIR", "./data"),
    "image_dir": env_path("IMAGE_DIR", "./data/images"),
    "index_dir": env_path("INDEX_DIR", "./data/indexes"),
    "image_index": env_path("FAISS_INDEX_PATH", "./data/indexes/image_clip.faiss"),
    "product_text_index": env_path("PRODUCT_TEXT_INDEX_PATH", "./data/indexes/product_text.faiss"),
    "chunk_text_index": env_path("CHUNK_TEXT_INDEX_PATH", "./data/indexes/chunk_text.faiss"),
    "product_map": env_path("PRODUCT_ID_MAP_PATH", "./data/indexes/product_id_map.json"),
    "chunk_map": env_path("CHUNK_ID_MAP_PATH", "./data/indexes/chunk_id_map.json"),
    "db_pool_min": int(os.getenv("DB_POOL_MIN", "2")),
    "db_pool_max": int(os.getenv("DB_POOL_MAX", "10")),
    "device": "cuda" if torch.cuda.is_available() and os.getenv("DEVICE", "auto").strip() != "cpu" else "cpu",
}

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


class SearchTextRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(10, ge=1, le=50)
    filters: dict[str, Any] | None = None


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=10)


class AppState:
    db_pool: SimpleConnectionPool | None = None
    product_text_index: faiss.Index | None = None
    chunk_text_index: faiss.Index | None = None
    image_index: faiss.Index | None = None
    product_text_ids: list[str] = []
    image_product_ids: list[str] = []
    chunk_ids: list[str] = []
    text_model: SentenceTransformer | None = None
    image_model: Any = None
    image_preprocess: Any = None
    image_model_name: str | None = None
    image_pretrained: str | None = None
    llm_client: Any = None
    llm_model_name: str | None = None
    device: str = CONFIG["device"]


state = AppState()


def jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    return value


def normalize_query_vector(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype="float32").reshape(1, -1)
    faiss.normalize_L2(vector)
    return vector


def score_from_inner_product(score: float) -> float:
    return max(0.0, min(1.0, (float(score) + 1.0) / 2.0))


def parse_query(query: str, filters: dict[str, Any] | None = None) -> dict[str, Any]:
    text = query.lower()
    parsed: dict[str, Any] = {
        "intent": "product_search",
        "semantic_query": query,
        "main_category": None,
        "brand": None,
        "price_min": None,
        "price_max": None,
        "min_rating": None,
        "evidence_need": None,
    }

    under_match = re.search(r"(?:under|below|less than|duoi|duoi)\s*\$?\s*(\d+(?:\.\d+)?)", text)
    if under_match:
        parsed["price_max"] = float(under_match.group(1))

    above_match = re.search(r"(?:over|above|more than|tren)\s*\$?\s*(\d+(?:\.\d+)?)", text)
    if above_match:
        parsed["price_min"] = float(above_match.group(1))

    rating_match = re.search(r"(\d(?:\.\d)?)\s*(?:stars?|rating)", text)
    if rating_match:
        parsed["min_rating"] = float(rating_match.group(1))
    elif any(word in text for word in ["highly rated", "top rated", "best rated", "review tot", "danh gia cao"]):
        parsed["min_rating"] = 4.0

    if any(word in text for word in ["negative", "bad review", "complaint", "khong tot", "danh gia xau"]):
        parsed["evidence_need"] = "review_negative"
    elif any(word in text for word in ["review", "users say", "positive", "tot", "hai long"]):
        parsed["evidence_need"] = "review_positive"
    elif any(word in text for word in ["feature", "spec", "ingredient", "detail"]):
        parsed["evidence_need"] = "features"

    if filters:
        for key in ["main_category", "brand", "price_min", "price_max", "min_rating", "evidence_need"]:
            if filters.get(key) not in (None, ""):
                parsed[key] = filters[key]

    return parsed


def get_db_connection():
    if not state.db_pool:
        raise RuntimeError("Database pool is not initialized")
    return state.db_pool.getconn()


def release_db_connection(conn):
    if state.db_pool and conn:
        state.db_pool.putconn(conn)


def get_db():
    conn = get_db_connection()
    try:
        conn.autocommit = True
        yield conn
    finally:
        release_db_connection(conn)


def init_db_pool() -> None:
    state.db_pool = SimpleConnectionPool(CONFIG["db_pool_min"], CONFIG["db_pool_max"], **DB_CONFIG)
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) FROM products")
            total = cursor.fetchone()[0]
        print(f"Database connected: {total} products")
    finally:
        release_db_connection(conn)


def close_db_pool() -> None:
    if state.db_pool:
        state.db_pool.closeall()
        state.db_pool = None


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_indexes_and_models() -> None:
    product_map = load_json(CONFIG["product_map"])
    chunk_map = load_json(CONFIG["chunk_map"])

    for key in ["product_text_index", "chunk_text_index", "image_index"]:
        if not CONFIG[key].exists():
            raise FileNotFoundError(CONFIG[key])

    state.product_text_index = faiss.read_index(str(CONFIG["product_text_index"]))
    state.chunk_text_index = faiss.read_index(str(CONFIG["chunk_text_index"]))
    state.image_index = faiss.read_index(str(CONFIG["image_index"]))

    state.product_text_ids = [str(item) for item in product_map.get("product_text", [])]
    state.image_product_ids = [str(item) for item in product_map.get("image_clip", [])]
    state.chunk_ids = [str(item) for item in chunk_map.get("chunk_text", [])]

    text_model_name = product_map.get("text_embedding_model") or "sentence-transformers/all-MiniLM-L6-v2"
    state.text_model = SentenceTransformer(text_model_name, device=state.device)

    state.image_model_name = product_map.get("image_model") or "ViT-B-32"
    state.image_pretrained = product_map.get("image_pretrained") or "laion2b_s34b_b79k"
    state.image_model, _, state.image_preprocess = open_clip.create_model_and_transforms(
        state.image_model_name,
        pretrained=state.image_pretrained,
        device=state.device,
    )
    state.image_model.eval()

    if GEMINI_API_KEY:
        state.llm_model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        state.llm_client = genai.Client(api_key=GEMINI_API_KEY)

    print("Indexes loaded")
    print(f"- product_text vectors: {state.product_text_index.ntotal}")
    print(f"- chunk_text vectors: {state.chunk_text_index.ntotal}")
    print(f"- image vectors: {state.image_index.ntotal}")
    print(f"- text model: {text_model_name}")
    print(f"- image model: {state.image_model_name}/{state.image_pretrained}")


def encode_text(text: str) -> np.ndarray:
    if not state.text_model:
        raise RuntimeError("Text model is not loaded")
    vector = state.text_model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
    return normalize_query_vector(vector)


def encode_image(image: Image.Image) -> np.ndarray:
    if not state.image_model or not state.image_preprocess:
        raise RuntimeError("Image model is not loaded")
    tensor = state.image_preprocess(image).unsqueeze(0).to(state.device)
    with torch.no_grad():
        features = state.image_model.encode_image(tensor)
        features = features / features.norm(dim=-1, keepdim=True)
    return normalize_query_vector(features.cpu().numpy())


def search_index(index: faiss.Index, vector: np.ndarray, ids: list[str], top_k: int) -> list[tuple[str, float]]:
    if index.ntotal == 0:
        return []
    top_k = min(top_k, index.ntotal)
    scores, indices = index.search(vector, top_k)
    results: list[tuple[str, float]] = []
    for raw_score, raw_idx in zip(scores[0], indices[0]):
        idx = int(raw_idx)
        if idx < 0 or idx >= len(ids):
            continue
        results.append((ids[idx], score_from_inner_product(float(raw_score))))
    return results


def fetch_products(conn, product_ids: list[str] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    cursor = conn.cursor(cursor_factory=RealDictCursor)
    try:
        if product_ids:
            cursor.execute("SELECT * FROM products WHERE product_id = ANY(%s)", (product_ids,))
        else:
            cursor.execute("SELECT * FROM products ORDER BY created_at DESC LIMIT %s", (limit or 50,))
        rows = [jsonable(dict(row)) for row in cursor.fetchall()]
        if not product_ids:
            return rows
        by_id = {row["product_id"]: row for row in rows}
        return [by_id[pid] for pid in product_ids if pid in by_id]
    finally:
        cursor.close()


def fetch_chunks(conn, chunk_ids: list[str] | None = None, product_ids: list[str] | None = None) -> list[dict[str, Any]]:
    cursor = conn.cursor(cursor_factory=RealDictCursor)
    try:
        if chunk_ids:
            cursor.execute("SELECT * FROM product_chunks WHERE chunk_id = ANY(%s)", (chunk_ids,))
        elif product_ids:
            cursor.execute(
                """
                SELECT *
                FROM product_chunks
                WHERE product_id = ANY(%s)
                ORDER BY
                    CASE chunk_type
                        WHEN 'review_positive' THEN 1
                        WHEN 'features' THEN 2
                        WHEN 'description' THEN 3
                        WHEN 'details' THEN 4
                        ELSE 5
                    END,
                    chunk_id
                """,
                (product_ids,),
            )
        else:
            return []
        return [jsonable(dict(row)) for row in cursor.fetchall()]
    finally:
        cursor.close()


def product_matches(product: dict[str, Any], parsed: dict[str, Any]) -> bool:
    if parsed.get("main_category"):
        wanted = str(parsed["main_category"]).lower()
        if wanted not in str(product.get("main_category") or "").lower():
            return False
    if parsed.get("brand"):
        wanted = str(parsed["brand"]).lower()
        if wanted not in str(product.get("brand") or "").lower():
            return False
    price = product.get("price")
    if parsed.get("price_min") is not None and (price is None or float(price) < float(parsed["price_min"])):
        return False
    if parsed.get("price_max") is not None and (price is None or float(price) > float(parsed["price_max"])):
        return False
    rating = product.get("average_rating")
    if parsed.get("min_rating") is not None and (rating is None or float(rating) < float(parsed["min_rating"])):
        return False
    return True


def rerank(
    products: list[dict[str, Any]],
    semantic_scores: dict[str, float],
    evidence_scores: dict[str, float],
    parsed: dict[str, Any],
) -> list[dict[str, Any]]:
    ranked = []
    for product in products:
        product_id = product["product_id"]
        semantic_score = semantic_scores.get(product_id, 0.0)
        metadata_score = 1.0 if product_matches(product, parsed) else 0.35
        price_score = 1.0
        if parsed.get("price_min") is not None or parsed.get("price_max") is not None:
            price_score = 1.0 if product_matches(product, {**parsed, "min_rating": None, "brand": None, "main_category": None}) else 0.0
        rating = product.get("average_rating")
        rating_score = min(float(rating or 0) / 5.0, 1.0)
        quality_score = 1.0 if product.get("image_path") else 0.4
        evidence_score = evidence_scores.get(product_id, 0.0)
        final_score = (
            0.40 * semantic_score
            + 0.20 * metadata_score
            + 0.15 * price_score
            + 0.10 * rating_score
            + 0.10 * evidence_score
            + 0.05 * quality_score
        )
        product["score"] = round(final_score, 4)
        product["semantic_score"] = round(semantic_score, 4)
        product["match_reasons"] = match_reasons(product, parsed, evidence_score)
        ranked.append(product)
    ranked.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    return ranked


def match_reasons(product: dict[str, Any], parsed: dict[str, Any], evidence_score: float) -> list[str]:
    reasons = []
    if parsed.get("price_max") is not None and product.get("price") is not None and float(product["price"]) <= float(parsed["price_max"]):
        reasons.append(f"price is under {parsed['price_max']}")
    if parsed.get("min_rating") is not None and product.get("average_rating") is not None and float(product["average_rating"]) >= float(parsed["min_rating"]):
        reasons.append("rating constraint matched")
    if evidence_score > 0:
        reasons.append("supporting evidence found in product chunks")
    if product.get("brand"):
        reasons.append(f"brand: {product['brand']}")
    if not reasons:
        reasons.append("semantic similarity match")
    return reasons[:4]


def select_evidence(
    product_ids: list[str],
    chunk_candidates: list[tuple[str, float]],
    chunks_by_id: dict[str, dict[str, Any]],
    parsed: dict[str, Any],
    max_per_product: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    evidence: dict[str, list[dict[str, Any]]] = {pid: [] for pid in product_ids}
    preferred_type = parsed.get("evidence_need")

    for chunk_id, score in chunk_candidates:
        chunk = chunks_by_id.get(chunk_id)
        if not chunk:
            continue
        product_id = chunk["product_id"]
        if product_id not in evidence or len(evidence[product_id]) >= max_per_product:
            continue
        item = {
            "chunk_id": chunk["chunk_id"],
            "product_id": product_id,
            "chunk_type": chunk.get("chunk_type"),
            "text": chunk.get("text"),
            "source": chunk.get("source"),
            "metadata": chunk.get("metadata") or {},
            "score": round(score, 4),
        }
        if preferred_type and chunk.get("chunk_type") == preferred_type:
            evidence[product_id].insert(0, item)
        else:
            evidence[product_id].append(item)

    return {pid: items[:max_per_product] for pid, items in evidence.items()}


def log_search(conn, query: str, search_type: str, parsed: dict[str, Any], products: list[dict[str, Any]], latency_ms: int) -> None:
    cursor = conn.cursor()
    try:
        retrieved_product_ids = [product["product_id"] for product in products]
        retrieved_chunk_ids = [
            chunk["chunk_id"]
            for product in products
            for chunk in product.get("evidence", [])
            if chunk.get("chunk_id")
        ]
        cursor.execute(
            """
            INSERT INTO search_logs (
                query, search_type, parsed_query, retrieved_product_ids, retrieved_chunk_ids, latency_ms
            ) VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (query, search_type, Json(parsed), Json(retrieved_product_ids), Json(retrieved_chunk_ids), latency_ms),
        )
    finally:
        cursor.close()


def image_url_for(product: dict[str, Any]) -> str | None:
    image_path = str(product.get("image_path") or "")
    if not image_path:
        return None
    if image_path.startswith("http"):
        return image_path
    return f"/images/{Path(image_path).name}"


def decorate_products(products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decorated = []
    for index, product in enumerate(products, start=1):
        item = jsonable(product)
        item["rank"] = index
        item["image_url_local"] = image_url_for(item)
        # Compatibility for older frontend widgets while the new UI migrates.
        item["product_name"] = item.get("title")
        item["category"] = item.get("main_category")
        item["rating"] = item.get("average_rating")
        item["reviews_count"] = item.get("rating_number")
        item["in_stock"] = True
        item["currency"] = "USD"
        item["similarity_score"] = item.get("score") or item.get("semantic_score")
        return_price = item.get("price")
        item["price_display"] = f"${float(return_price):.2f}" if return_price is not None else "N/A"
        decorated.append(item)
    return decorated


def run_text_retrieval(conn, query: str, top_k: int, filters: dict[str, Any] | None = None) -> dict[str, Any]:
    start = time.time()
    parsed = parse_query(query, filters)
    vector = encode_text(parsed["semantic_query"])

    product_candidates = search_index(state.product_text_index, vector, state.product_text_ids, max(top_k * 8, 50))
    chunk_candidates = search_index(state.chunk_text_index, vector, state.chunk_ids, max(top_k * 12, 80))

    semantic_scores: dict[str, float] = {}
    for product_id, score in product_candidates:
        semantic_scores[product_id] = max(semantic_scores.get(product_id, 0.0), score)

    chunks = fetch_chunks(conn, chunk_ids=[chunk_id for chunk_id, _ in chunk_candidates])
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    evidence_scores: dict[str, float] = {}
    for chunk_id, score in chunk_candidates:
        chunk = chunks_by_id.get(chunk_id)
        if chunk:
            product_id = chunk["product_id"]
            evidence_scores[product_id] = max(evidence_scores.get(product_id, 0.0), score)
            semantic_scores[product_id] = max(semantic_scores.get(product_id, 0.0), score * 0.92)

    candidate_ids = list(dict.fromkeys([pid for pid, _ in product_candidates] + [chunks_by_id[cid]["product_id"] for cid, _ in chunk_candidates if cid in chunks_by_id]))
    products = fetch_products(conn, candidate_ids)
    if any(parsed.get(key) is not None for key in ["main_category", "brand", "price_min", "price_max", "min_rating"]):
        filtered = [product for product in products if product_matches(product, parsed)]
        products = filtered or products

    ranked = rerank(products, semantic_scores, evidence_scores, parsed)[:top_k]
    evidence = select_evidence([product["product_id"] for product in ranked], chunk_candidates, chunks_by_id, parsed)
    for product in ranked:
        product["evidence"] = evidence.get(product["product_id"], [])

    latency_ms = int((time.time() - start) * 1000)
    ranked = decorate_products(ranked)
    log_search(conn, query, "text", parsed, ranked, latency_ms)
    return {
        "query": query,
        "search_type": "text",
        "parsed_query": parsed,
        "results": ranked,
        "products": ranked,
        "total_results": len(ranked),
        "latency_ms": latency_ms,
        "search_time_ms": latency_ms,
        "ai_message": grounded_recommendation(query, ranked[:3], parsed, concise=True),
    }


def run_image_retrieval(conn, image: Image.Image, top_k: int, text: str | None = None, weight: float = 0.6) -> dict[str, Any]:
    start = time.time()
    parsed = parse_query(text or "visual product similarity")
    image_vector = encode_image(image)
    image_candidates = search_index(state.image_index, image_vector, state.image_product_ids, max(top_k * 8, 50))

    semantic_scores = {product_id: score * weight for product_id, score in image_candidates}
    search_type = "image"
    chunk_candidates: list[tuple[str, float]] = []

    if text:
        search_type = "multimodal"
        text_vector = encode_text(parsed["semantic_query"])
        text_candidates = search_index(state.product_text_index, text_vector, state.product_text_ids, max(top_k * 8, 50))
        chunk_candidates = search_index(state.chunk_text_index, text_vector, state.chunk_ids, max(top_k * 12, 80))
        for product_id, score in text_candidates:
            semantic_scores[product_id] = max(semantic_scores.get(product_id, 0.0), score * (1.0 - weight))

    chunks = fetch_chunks(conn, chunk_ids=[chunk_id for chunk_id, _ in chunk_candidates]) if chunk_candidates else []
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    evidence_scores: dict[str, float] = {}
    for chunk_id, score in chunk_candidates:
        chunk = chunks_by_id.get(chunk_id)
        if chunk:
            product_id = chunk["product_id"]
            evidence_scores[product_id] = max(evidence_scores.get(product_id, 0.0), score)

    candidate_ids = list(dict.fromkeys([pid for pid, _ in image_candidates] + list(semantic_scores.keys())))
    products = fetch_products(conn, candidate_ids)
    ranked = rerank(products, semantic_scores, evidence_scores, parsed)[:top_k]
    evidence = select_evidence([product["product_id"] for product in ranked], chunk_candidates, chunks_by_id, parsed)
    for product in ranked:
        product["evidence"] = evidence.get(product["product_id"], [])

    latency_ms = int((time.time() - start) * 1000)
    ranked = decorate_products(ranked)
    log_search(conn, text or "image search", search_type, parsed, ranked, latency_ms)
    return {
        "query": text or "image search",
        "search_type": search_type,
        "parsed_query": parsed,
        "results": ranked,
        "products": ranked,
        "total_results": len(ranked),
        "latency_ms": latency_ms,
        "search_time_ms": latency_ms,
        "ai_message": grounded_recommendation(text or "Find visually similar products", ranked[:3], parsed, concise=True),
    }


def grounded_recommendation(query: str, products: list[dict[str, Any]], parsed: dict[str, Any], concise: bool = False) -> str:
    if not products:
        return "No matching products were found."

    fallback = []
    for product in products[:3]:
        title = product.get("title") or product.get("product_name")
        reason = ", ".join(product.get("match_reasons") or ["semantic match"])
        fallback.append(f"{title}: {reason}")
    fallback_text = " | ".join(fallback)

    if not state.llm_client:
        return fallback_text

    evidence_lines = []
    for product in products[:3]:
        chunks = product.get("evidence") or []
        chunk_text = " ".join(str(chunk.get("text", ""))[:220] for chunk in chunks[:2])
        evidence_lines.append(
            json.dumps(
                {
                    "product_id": product.get("product_id"),
                    "title": product.get("title"),
                    "price": product.get("price"),
                    "rating": product.get("average_rating"),
                    "evidence": chunk_text,
                },
                ensure_ascii=False,
            )
        )
    prompt = (
        "Use only the provided product metadata and evidence. "
        "Do not invent missing facts. If price/details are missing, say unavailable. "
        "Answer in concise Vietnamese.\n\n"
        f"User query: {query}\n"
        f"Parsed query: {json.dumps(parsed, ensure_ascii=False)}\n"
        "Products:\n"
        + "\n".join(evidence_lines)
    )
    if concise:
        prompt += "\nReturn 2-3 short sentences, not markdown."

    try:
        response = state.llm_client.models.generate_content(
            model=state.llm_model_name or "gemini-1.5-flash",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as exc:
        print(f"LLM recommendation failed: {exc}")
        if "API_KEY_INVALID" in str(exc) or "API key expired" in str(exc):
            state.llm_client = None
        return fallback_text


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_indexes_and_models()
    init_db_pool()
    try:
        yield
    finally:
        close_db_pool()


app = FastAPI(
    title="Modern Multimodal RAG Product Search",
    description="FastAPI backend for product text/image search, hybrid retrieval, evidence chunks, and grounded recommendations.",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if CONFIG["image_dir"].exists():
    app.mount("/images", StaticFiles(directory=str(CONFIG["image_dir"])), name="images")


@app.get("/")
def root():
    return {
        "name": "Modern Multimodal RAG Product Search",
        "version": "3.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }


@app.get("/api/health")
@app.get("/health")
def health(conn=Depends(get_db)):
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT COUNT(*) FROM products")
        product_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM product_chunks")
        chunk_count = cursor.fetchone()[0]
    finally:
        cursor.close()
    return {
        "status": "healthy",
        "database_connected": True,
        "models_loaded": state.text_model is not None and state.image_model is not None,
        "indexes_loaded": {
            "product_text": state.product_text_index is not None,
            "chunk_text": state.chunk_text_index is not None,
            "image_clip": state.image_index is not None,
        },
        "counts": {
            "products": product_count,
            "chunks": chunk_count,
            "product_text_vectors": state.product_text_index.ntotal if state.product_text_index else 0,
            "chunk_text_vectors": state.chunk_text_index.ntotal if state.chunk_text_index else 0,
            "image_vectors": state.image_index.ntotal if state.image_index else 0,
        },
        "device": state.device,
        "image_model": state.image_model_name,
        "image_pretrained": state.image_pretrained,
    }


@app.post("/api/search/text")
def api_search_text(payload: SearchTextRequest, conn=Depends(get_db)):
    return run_text_retrieval(conn, payload.query, payload.top_k, payload.filters)


@app.get("/search/text")
def legacy_search_text(
    query: str = Query(..., min_length=1),
    k: int = Query(10, ge=1, le=50),
    conn=Depends(get_db),
):
    return run_text_retrieval(conn, query, k)


@app.post("/api/search/image")
@app.post("/search/image")
def api_search_image(
    file: UploadFile = File(...),
    k: int = Query(10, ge=1, le=50),
    conn=Depends(get_db),
):
    try:
        image = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc
    return run_image_retrieval(conn, image, k)


@app.post("/api/search/multimodal")
@app.post("/search/multimodal")
def api_search_multimodal(
    file: UploadFile = File(...),
    text: str = Form(...),
    k: int = Form(10),
    weight: float = Form(0.6),
    conn=Depends(get_db),
):
    try:
        image = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc
    return run_image_retrieval(conn, image, max(1, min(k, 50)), text=text, weight=max(0.0, min(weight, 1.0)))


@app.post("/api/recommend")
def recommend(payload: RecommendRequest, conn=Depends(get_db)):
    result = run_text_retrieval(conn, payload.query, payload.top_k)
    return {
        "query": payload.query,
        "parsed_query": result["parsed_query"],
        "answer": grounded_recommendation(payload.query, result["results"], result["parsed_query"]),
        "recommended_products": [
            {
                "product_id": product["product_id"],
                "title": product["title"],
                "reason": "; ".join(product.get("match_reasons") or []),
                "evidence_chunk_ids": [chunk["chunk_id"] for chunk in product.get("evidence", [])],
            }
            for product in result["results"]
        ],
        "limitations": ["Recommendations are grounded in the local product metadata and retrieved chunks only."],
    }


@app.get("/api/products/{product_id}")
@app.get("/products/{product_id}")
def get_product(product_id: str, conn=Depends(get_db)):
    products = fetch_products(conn, [product_id])
    if not products:
        raise HTTPException(status_code=404, detail=f"Product not found: {product_id}")
    product = decorate_products(products)[0]
    product["evidence"] = fetch_chunks(conn, product_ids=[product_id])[:8]
    return product


@app.get("/api/products/{product_id}/chunks")
def get_product_chunks(product_id: str, conn=Depends(get_db)):
    return {"product_id": product_id, "chunks": fetch_chunks(conn, product_ids=[product_id])}


@app.get("/api/products")
@app.get("/products")
def list_products(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    brand: str | None = None,
    category: str | None = None,
    min_rating: float | None = None,
    max_price: float | None = None,
    conn=Depends(get_db),
):
    cursor = conn.cursor(cursor_factory=RealDictCursor)
    conditions = []
    params: list[Any] = []
    if brand:
        conditions.append("brand ILIKE %s")
        params.append(f"%{brand}%")
    if category:
        conditions.append("main_category ILIKE %s")
        params.append(f"%{category}%")
    if min_rating is not None:
        conditions.append("average_rating >= %s")
        params.append(min_rating)
    if max_price is not None:
        conditions.append("price <= %s")
        params.append(max_price)
    where = " AND ".join(conditions) if conditions else "TRUE"
    try:
        cursor.execute(
            f"SELECT * FROM products WHERE {where} ORDER BY rating_number DESC NULLS LAST LIMIT %s OFFSET %s",
            [*params, limit, skip],
        )
        return decorate_products([jsonable(dict(row)) for row in cursor.fetchall()])
    finally:
        cursor.close()


@app.get("/api/categories")
@app.get("/categories")
def categories(conn=Depends(get_db)):
    cursor = conn.cursor(cursor_factory=RealDictCursor)
    try:
        cursor.execute(
            """
            SELECT main_category AS name, COUNT(*) AS count
            FROM products
            GROUP BY main_category
            ORDER BY count DESC
            """
        )
        rows = [jsonable(dict(row)) for row in cursor.fetchall()]
        return {"total_categories": len(rows), "categories": rows}
    finally:
        cursor.close()


@app.get("/api/stats")
@app.get("/stats")
def stats(conn=Depends(get_db)):
    cursor = conn.cursor(cursor_factory=RealDictCursor)
    try:
        cursor.execute("SELECT COUNT(*) AS products FROM products")
        product_count = cursor.fetchone()["products"]
        cursor.execute("SELECT COUNT(*) AS chunks FROM product_chunks")
        chunk_count = cursor.fetchone()["chunks"]
        cursor.execute("SELECT COUNT(DISTINCT brand) AS brands FROM products")
        brand_count = cursor.fetchone()["brands"]
        cursor.execute("SELECT MIN(price) AS min_price, MAX(price) AS max_price, AVG(price) AS avg_price FROM products")
        price = jsonable(dict(cursor.fetchone()))
        return {
            "products": product_count,
            "chunks": chunk_count,
            "brands": brand_count,
            "price": price,
        }
    finally:
        cursor.close()


@app.post("/api/evaluate/retrieval")
def evaluation_report():
    report_path = CONFIG["data_dir"] / "processed" / "evaluation_report.json"
    summary_path = CONFIG["data_dir"] / "processed" / "evaluation_summary.md"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="evaluation_report.json not found")
    return {
        "report": json.loads(report_path.read_text(encoding="utf-8")),
        "summary_markdown": summary_path.read_text(encoding="utf-8") if summary_path.exists() else None,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=CONFIG["api_host"], port=CONFIG["api_port"], reload=False)
