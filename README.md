# ProductSearch - Modern Multimodal RAG Product Search

ProductSearch is a multimodal product retrieval and recommendation system using FastAPI, React/Vite, PostgreSQL, FAISS, OpenCLIP, SentenceTransformers, and evidence-grounded LLM recommendations.

> This repository does **not** include dataset files, downloaded images, FAISS indexes, model cache files, or local secrets. Anyone running the project must prepare data locally in the required format.

## Main Features

- Text product search over product metadata.
- Image similarity search with pretrained OpenCLIP embeddings.
- Multimodal search with image + text signals.
- Chunk-level evidence retrieval over descriptions, features, details, and reviews.
- Hybrid filtering by brand, price, rating, and category.
- Reranking with semantic, metadata, price, rating, evidence, and quality scores.
- Optional Gemini recommendation grounded in retrieved products and evidence.
- Retrieval evaluation with Recall@K, MRR, NDCG@10, constraint match rate, category accuracy, and latency.

## Repository Contents

```text
.
  main.py                    FastAPI backend
  docker-compose.yml         PostgreSQL + backend + frontend services
  Dockerfile                 Backend Docker image
  requirements.txt           Python dependencies
  scripts/                   Dataset, import, indexing, and evaluation pipeline
  FE/TVDL/                   React/Vite frontend
  Architecture.md            System architecture notes
```

Not included in Git:

```text
data/
images/
backups/
.env
.venv/
node_modules/
*.faiss
*.npy
model caches
```

## Required Data Format

Before running the app, prepare these files locally:

```text
data/
  processed/
    products_with_images.csv
    reviews.csv
    product_chunks.jsonl
    eval_queries.csv                 optional, needed for evaluation
    evaluation_report.json            optional, created by evaluation
    evaluation_summary.md             optional, created by evaluation
  images/
    <product_id>.jpg
  indexes/
    image_clip.faiss
    product_text.faiss
    chunk_text.faiss
    product_id_map.json
    chunk_id_map.json
```

### `products_with_images.csv`

Required columns:

```text
product_id
title
main_category
category_path
brand
price
average_rating
rating_number
image_url
image_path
description
features
details
source
```

Notes:

- `product_id` must be stable and unique.
- `image_path` should point to a local file such as `data/images/B00ABC.jpg`.
- `price`, `average_rating`, and `rating_number` may be empty if unavailable.
- `source` can be `amazon_reviews_2023`, `shopee_public`, `custom_dataset`, etc.

### `reviews.csv`

Required columns:

```text
review_id
product_id
rating
review_title
review_text
helpful_vote
verified_purchase
timestamp
source
```

If your dataset has no reviews, create an empty CSV with the header above. Search will still work, but evidence retrieval and recommendations will be weaker.

### `product_chunks.jsonl`

Each line must be a JSON object:

```json
{
  "chunk_id": "B00ABC_review_positive_0001",
  "product_id": "B00ABC",
  "chunk_type": "review_positive",
  "text": "Users mention that the product is gentle and smells good.",
  "source": "custom_review",
  "metadata": {
    "rating": 5,
    "verified_purchase": true
  }
}
```

Recommended `chunk_type` values:

```text
description
features
details
review_positive
review_negative
review_neutral
review_summary
```

## Setup

Create a local environment file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` if needed. Do not commit `.env`.

Install Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install frontend dependencies:

```powershell
cd FE\TVDL
npm.cmd install
cd ..\..
```

## Option A - Bring Your Own Prepared Data

Use this path if you already have data in the required format.

1. Place files under:

```text
data/processed/
data/images/
```

2. Build FAISS indexes:

```powershell
.\.venv\Scripts\python.exe scripts\06_build_indexes.py `
  --products data\processed\products_with_images.csv `
  --chunks data\processed\product_chunks.jsonl `
  --image-dir data\images `
  --index-dir data\indexes
```

3. Start PostgreSQL:

```powershell
docker compose up -d postgres
```

4. Import products and chunks:

```powershell
.\.venv\Scripts\python.exe scripts\05_import_db.py `
  --products data\processed\products_with_images.csv `
  --chunks data\processed\product_chunks.jsonl `
  --reset
```

5. Run backend:

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
.\.venv\Scripts\python.exe main.py
```

6. Run frontend in another terminal:

```powershell
cd FE\TVDL
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

Open:

```text
Frontend: http://127.0.0.1:5173
Backend docs: http://127.0.0.1:8000/docs
Health: http://127.0.0.1:8000/api/health
```

## Option B - Build the Sample Amazon Reviews 2023 Data

This path downloads and prepares a small reproducible subset from `McAuley-Lab/Amazon-Reviews-2023`.

```powershell
.\.venv\Scripts\python.exe scripts\00_clear_old_dataset.py --backup

.\.venv\Scripts\python.exe scripts\01_download_amazon_subset.py `
  --category All_Beauty `
  --max-products 500 `
  --max-reviews 3000 `
  --min-reviews-per-product 3 `
  --output-dir data\raw\amazon_reviews_2023

.\.venv\Scripts\python.exe scripts\02_prepare_products.py `
  --raw-dir data\raw\amazon_reviews_2023 `
  --output-dir data\processed

.\.venv\Scripts\python.exe scripts\03_download_images.py `
  --products data\processed\products.csv `
  --image-dir data\images

.\.venv\Scripts\python.exe scripts\04_build_chunks.py `
  --products data\processed\products_with_images.csv `
  --reviews data\processed\reviews.csv `
  --output data\processed\product_chunks.jsonl `
  --max-reviews-per-product 8

docker compose up -d postgres

.\.venv\Scripts\python.exe scripts\05_import_db.py `
  --products data\processed\products_with_images.csv `
  --chunks data\processed\product_chunks.jsonl `
  --reset

.\.venv\Scripts\python.exe scripts\06_build_indexes.py `
  --products data\processed\products_with_images.csv `
  --chunks data\processed\product_chunks.jsonl `
  --image-dir data\images `
  --index-dir data\indexes
```

Optional evaluation:

```powershell
.\.venv\Scripts\python.exe scripts\07_generate_eval_queries.py `
  --products data\processed\products_with_images.csv `
  --chunks data\processed\product_chunks.jsonl `
  --output data\processed\eval_queries.csv `
  --num-queries 50

.\.venv\Scripts\python.exe scripts\08_evaluate_retrieval.py `
  --eval data\processed\eval_queries.csv `
  --top-k 10 `
  --output data\processed\evaluation_report.json
```

Then run backend and frontend as shown in Option A.

## Full Docker Run

After data and indexes exist locally:

```powershell
docker compose up --build
```

The backend container mounts local `./data` into `/app/data`. The dataset and FAISS indexes are still outside the Docker image.

## API Endpoints

```text
GET  /api/health
GET  /api/products
GET  /api/products/{product_id}
GET  /api/products/{product_id}/chunks
POST /api/search/text
POST /api/search/image
POST /api/search/multimodal
POST /api/recommend
POST /api/evaluate/retrieval
```

Text search example:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/api/search/text `
  -ContentType 'application/json' `
  -Body '{"query":"highly rated hydrating product under 20 dollars","top_k":5}'
```

## Replacing the Dataset

To use another product dataset:

1. Convert product metadata to `products_with_images.csv`.
2. Convert reviews to `reviews.csv`, or create an empty reviews file with the required header.
3. Create `product_chunks.jsonl`.
4. Save local product images under `data/images`.
5. Rebuild FAISS indexes with `scripts/06_build_indexes.py`.
6. Re-import PostgreSQL with `scripts/05_import_db.py --reset`.
7. Restart backend.

No frontend/backend code changes are required if the schema stays the same.

## Notes

- The system uses pretrained models; it does not train CLIP locally.
- Large artifacts must stay out of Git.
- If `GEMINI_API_KEY` is empty or invalid, recommendations fall back to retrieved match reasons and evidence.
- For Vietnamese or multilingual datasets, consider changing the text embedding model in `scripts/06_build_indexes.py` to a multilingual SentenceTransformer model and rebuilding indexes.
