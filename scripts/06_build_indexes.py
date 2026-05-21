from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import open_clip
from _pipeline_common import clean_text, ensure_dir, read_jsonl


def write_faiss(path: Path, vectors: np.ndarray) -> None:
    vectors = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(path))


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


def build_text_indexes(
    products: pd.DataFrame,
    chunks: list[dict[str, Any]],
    index_dir: Path,
    model_name: str,
    batch_size: int,
) -> dict[str, Any]:
    model = SentenceTransformer(model_name)

    product_ids = products["product_id"].astype(str).tolist()
    product_texts = [product_text(row) for row in products.to_dict("records")]
    product_vectors = model.encode(
        product_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    write_faiss(index_dir / "product_text.faiss", product_vectors)

    chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
    chunk_texts = [clean_text(chunk.get("text")) for chunk in chunks]
    chunk_vectors = model.encode(
        chunk_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    write_faiss(index_dir / "chunk_text.faiss", chunk_vectors)

    return {
        "product_ids": product_ids,
        "chunk_ids": chunk_ids,
        "text_embedding_model": model_name,
    }


def build_image_index(
    products: pd.DataFrame,
    index_dir: Path,
    image_model: str,
    image_pretrained: str,
    batch_size: int,
) -> dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        image_model,
        pretrained=image_pretrained,
        device=device,
    )
    model.eval()

    image_vectors = []
    image_product_ids = []
    batch_tensors = []
    batch_ids = []

    def flush_batch() -> None:
        if not batch_tensors:
            return
        image_batch = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            features = model.encode_image(image_batch)
            features = features / features.norm(dim=-1, keepdim=True)
        image_vectors.extend(features.cpu().numpy())
        image_product_ids.extend(batch_ids)
        batch_tensors.clear()
        batch_ids.clear()

    for row in tqdm(products.to_dict("records"), desc="Encoding images"):
        image_path = Path(str(row.get("image_path", "")))
        if not image_path.exists():
            continue
        try:
            image = Image.open(image_path).convert("RGB")
            batch_tensors.append(preprocess(image))
            batch_ids.append(str(row.get("product_id")))
            if len(batch_tensors) >= batch_size:
                flush_batch()
        except Exception:
            continue
    flush_batch()

    if image_vectors:
        write_faiss(index_dir / "image_clip.faiss", np.asarray(image_vectors, dtype="float32"))
    else:
        dimension = getattr(model.visual, "output_dim", 512)
        empty = np.zeros((0, int(dimension)), dtype="float32")
        write_faiss(index_dir / "image_clip.faiss", empty)

    return {
        "image_product_ids": image_product_ids,
        "image_model": image_model,
        "image_pretrained": image_pretrained,
        "device": device,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build product text, chunk text, and image FAISS indexes.")
    parser.add_argument("--products", default="data/processed/products_with_images.csv")
    parser.add_argument("--chunks", default="data/processed/product_chunks.jsonl")
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--index-dir", default="data/indexes")
    parser.add_argument("--text-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--image-model", default="ViT-B-32")
    parser.add_argument("--image-pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--skip-images", action="store_true")
    args = parser.parse_args()

    products = pd.read_csv(args.products).fillna("")
    chunks = list(read_jsonl(args.chunks))
    index_dir = ensure_dir(args.index_dir)

    maps = build_text_indexes(products, chunks, index_dir, args.text_model, args.batch_size)
    if not args.skip_images:
        maps.update(build_image_index(products, index_dir, args.image_model, args.image_pretrained, args.batch_size))

    (index_dir / "product_id_map.json").write_text(
        json.dumps(
            {
                "product_text": maps["product_ids"],
                "image_clip": maps.get("image_product_ids", []),
                "text_embedding_model": maps["text_embedding_model"],
                "image_model": maps.get("image_model"),
                "image_pretrained": maps.get("image_pretrained"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (index_dir / "chunk_id_map.json").write_text(
        json.dumps(
            {
                "chunk_text": maps["chunk_ids"],
                "text_embedding_model": maps["text_embedding_model"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("FAISS index build completed.")
    print(f"Products indexed for text: {len(maps['product_ids'])}")
    print(f"Chunks indexed: {len(maps['chunk_ids'])}")
    print(f"Products indexed for image: {len(maps.get('image_product_ids', []))}")
    print(f"Index directory: {index_dir}")


if __name__ == "__main__":
    main()
