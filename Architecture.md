# Architecture.md — Modern Multimodal RAG Product Search & Recommendation System

## 1. Overview

This project is upgraded from a basic multimodal product search demo into a modern product retrieval and recommendation platform.

The system supports:

- Product search by text.
- Product search by image.
- Product search by combined text + image input.
- Real-world product metadata and review-based evidence retrieval.
- Hybrid retrieval using metadata filters and vector similarity.
- Chunk-level RAG over product descriptions, features, details, and reviews.
- Reranking to improve relevance and constraint satisfaction.
- LLM-based recommendation with grounded evidence.
- Retrieval evaluation using Recall@K, MRR, NDCG@K, constraint match rate, and latency.

The upgraded project keeps the original strengths of the existing stack: FastAPI, React/Vite, PostgreSQL, CLIP, and FAISS. It adds a structured data pipeline, product chunks, multi-index retrieval, reranking, evidence selection, and evaluation.

---

## 2. Main objective

The target system is:

```text
Modern Multimodal RAG Product Search & Recommendation System
```

The system should behave like a realistic e-commerce AI search assistant:

```text
User asks: "Find a highly rated hydrating beauty product with positive reviews."
System:
  1. Parses the query.
  2. Applies metadata constraints.
  3. Retrieves candidate products from vector indexes.
  4. Retrieves review/description evidence chunks.
  5. Reranks candidates.
  6. Generates a grounded recommendation.
  7. Displays product cards with evidence and match reasons.
```

---

## 3. Dataset architecture

### 3.1 Main dataset source

The main dataset is based on:

```text
McAuley-Lab/Amazon-Reviews-2023
Category: All_Beauty
Configs:
  raw_review_All_Beauty
  raw_meta_All_Beauty
```

This source provides:

```text
Product metadata
Product descriptions
Product features
Product details
Product prices when available
Product ratings
Product images
User reviews
Helpful votes
Verified purchase flags
```

### 3.2 Dataset target size

Development version:

```text
300–500 products
1,500–3,000 reviews
1,000–3,000 chunks
30–50 eval queries
```

CV-ready version:

```text
2,000–3,000 products
10,000–20,000 reviews
6,000–15,000 chunks
100–200 eval queries
```

### 3.3 Processed dataset files

```text
data/processed/products.csv
```

Contains one row per product.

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

```text
data/processed/reviews.csv
```

Contains normalized user reviews.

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

```text
data/processed/product_chunks.jsonl
```

Contains RAG chunks.

Each row:

```json
{
  "chunk_id": "B00YQ6X8EO_review_positive_0001",
  "product_id": "B00YQ6X8EO",
  "chunk_type": "review_positive",
  "text": "...",
  "source": "amazon_review",
  "metadata": {
    "rating": 5.0,
    "helpful_vote": 0,
    "verified_purchase": true
  }
}
```

```text
data/processed/eval_queries.csv
```

Contains retrieval evaluation queries.

Required columns:

```text
query_id
query
query_type
expected_product_id
expected_category
constraints
expected_chunk_type
```

---

## 4. High-level system architecture

```mermaid
graph TD
    A[User] --> B[React Frontend]
    B --> C[FastAPI Backend]

    C --> D[Query Understanding]
    D --> E[Metadata Filter]

    E --> F1[Image Retrieval: CLIP + FAISS]
    E --> F2[Product Text Retrieval: Text Embedding + FAISS]
    E --> F3[Chunk Retrieval: Review/Feature/Detail Chunks + FAISS]

    F1 --> G[Candidate Fusion]
    F2 --> G
    F3 --> G

    G --> H[Reranker]
    H --> I[Evidence Selector]
    I --> J[LLM Grounded Recommendation]

    C --> K[(PostgreSQL)]
    K --> E
    K --> I

    J --> C
    C --> B
    B --> A

    C --> L[Search Logs]
    L --> K
```

---

## 5. Backend architecture

### 5.1 Recommended backend structure

```text
backend/
  app/
    main.py
    core/
      config.py
      logging.py
    db/
      connection.py
      repositories.py
    schemas/
      product.py
      search.py
      recommendation.py
    services/
      query_parser.py
      embedding_service.py
      faiss_service.py
      hybrid_retriever.py
      reranker.py
      evidence_selector.py
      llm_recommender.py
      search_logger.py
    api/
      health.py
      products.py
      search.py
      recommend.py
```

If the original repository is flat, this structure can be introduced gradually. The first priority is not refactoring for its own sake, but isolating the new retrieval pipeline into clear services.

### 5.2 Backend components

#### FastAPI

Responsibilities:

```text
Expose REST APIs
Validate requests and responses
Call retrieval and recommendation services
Return product cards, evidence, and match reasons
Log search requests
```

#### PostgreSQL

Responsibilities:

```text
Store products
Store chunks
Store search logs
Support metadata filtering by category, brand, price, rating
```

#### CLIP model

Responsibilities:

```text
Encode product images
Encode uploaded user images
Support visual similarity search
Support multimodal search when combined with text signals
```

#### Text embedding model

Responsibilities:

```text
Encode product title/description/features
Encode product chunks
Encode user text queries
Support product text search and evidence chunk retrieval
```

#### FAISS

Responsibilities:

```text
Store image vectors
Store product text vectors
Store chunk text vectors
Return top-k nearest candidates efficiently
```

#### LLM recommender

Responsibilities:

```text
Generate final recommendation text
Explain why each product is recommended
Use retrieved evidence only
Return structured JSON
Avoid hallucinating missing facts
```

---

## 6. Database schema

### 6.1 products table

```sql
CREATE TABLE products (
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
```

### 6.2 product_chunks table

```sql
CREATE TABLE product_chunks (
    chunk_id VARCHAR PRIMARY KEY,
    product_id VARCHAR REFERENCES products(product_id) ON DELETE CASCADE,
    chunk_type VARCHAR,
    text TEXT NOT NULL,
    source TEXT,
    metadata JSONB,
    created_at TIMESTAMP DEFAULT NOW()
);
```

### 6.3 search_logs table

```sql
CREATE TABLE search_logs (
    id SERIAL PRIMARY KEY,
    query TEXT,
    search_type VARCHAR,
    parsed_query JSONB,
    retrieved_product_ids JSONB,
    retrieved_chunk_ids JSONB,
    latency_ms INTEGER,
    created_at TIMESTAMP DEFAULT NOW()
);
```

### 6.4 Recommended indexes

```sql
CREATE INDEX idx_products_category ON products(main_category);
CREATE INDEX idx_products_brand ON products(brand);
CREATE INDEX idx_products_price ON products(price);
CREATE INDEX idx_products_rating ON products(average_rating);
CREATE INDEX idx_chunks_product_id ON product_chunks(product_id);
CREATE INDEX idx_chunks_type ON product_chunks(chunk_type);
```

---

## 7. Vector index architecture

The upgraded system uses three separate FAISS indexes.

### 7.1 Image index

```text
data/indexes/image_clip.faiss
```

Input:

```text
Product image
```

Embedding:

```text
CLIP image embedding
```

Purpose:

```text
Find visually similar products
Support image search and multimodal search
```

### 7.2 Product text index

```text
data/indexes/product_text.faiss
```

Input text:

```text
title + main_category + brand + description + features
```

Purpose:

```text
Find products matching semantic product queries
```

### 7.3 Chunk text index

```text
data/indexes/chunk_text.faiss
```

Input text:

```text
product_chunks.text
```

Purpose:

```text
Retrieve evidence from reviews, features, details, and descriptions
```

### 7.4 ID maps

```text
data/indexes/product_id_map.json
data/indexes/chunk_id_map.json
```

These maps connect FAISS row positions to product IDs and chunk IDs.

---

## 8. Retrieval pipeline

### 8.1 Text search

```mermaid
sequenceDiagram
    participant U as User
    participant FE as Frontend
    participant API as FastAPI
    participant QP as Query Parser
    participant DB as PostgreSQL
    participant VS as FAISS Services
    participant RR as Reranker
    participant EV as Evidence Selector

    U->>FE: Submit text query
    FE->>API: POST /api/search/text
    API->>QP: Parse query
    QP-->>API: semantic query + filters
    API->>DB: Apply metadata filters
    DB-->>API: candidate product IDs
    API->>VS: Search product_text + chunk_text indexes
    VS-->>API: product candidates + chunk candidates
    API->>RR: Rerank candidates
    RR-->>API: ranked products
    API->>EV: Select evidence chunks
    EV-->>API: evidence per product
    API-->>FE: products + reasons + evidence
    FE-->>U: Render product cards
```

### 8.2 Image search

```text
Uploaded image
→ CLIP image embedding
→ image_clip.faiss
→ candidate products
→ PostgreSQL metadata lookup
→ optional reranking by rating/image quality
→ product cards
```

### 8.3 Multimodal search

```text
Uploaded image + text query
→ CLIP image retrieval
→ text product retrieval
→ chunk evidence retrieval
→ candidate fusion
→ metadata filtering
→ reranking
→ grounded recommendation
```

---

## 9. Query understanding

The query parser converts natural language into structured constraints.

Example input:

```text
Find a highly rated hydrating product under 20 dollars
```

Example output:

```json
{
  "intent": "product_search",
  "semantic_query": "hydrating beauty product highly rated",
  "main_category": "All Beauty",
  "brand": null,
  "price_min": null,
  "price_max": 20.0,
  "min_rating": 4.0,
  "evidence_need": "review_positive"
}
```

Implementation priority:

```text
Version 1: rule-based parser
Version 2: LLM-assisted parser with JSON output
Version 3: multilingual parser for Vietnamese queries
```

---

## 10. Hybrid retrieval

Hybrid retrieval combines:

```text
Metadata filtering
Product text vector search
Chunk vector search
Image vector search
Candidate fusion
Reranking
```

Metadata filters include:

```text
category
brand
price_min
price_max
min_rating
rating_number
```

The product text index is used for product-level semantic matching. The chunk index is used for evidence-level matching. The image index is used for visual similarity.

---

## 11. Reranking architecture

Initial reranking formula:

```text
final_score =
  0.40 * semantic_score
+ 0.20 * metadata_match_score
+ 0.15 * price_match_score
+ 0.10 * rating_score
+ 0.10 * evidence_score
+ 0.05 * quality_score
```

Definitions:

```text
semantic_score: normalized vector similarity
metadata_match_score: category/brand/constraint match
price_match_score: whether price satisfies query constraints
a rating_score: normalized average rating and rating count
evidence_score: whether useful chunks were retrieved
quality_score: image availability or metadata completeness
```

If price is missing, do not penalize too harshly. Mark price as unavailable and let evidence/semantic score dominate.

Future reranking options:

```text
Cross-encoder reranker
LLM reranker
Learning-to-rank model
User feedback-based reranker
```

---

## 12. Evidence selection

Evidence selection chooses chunks to support the final recommendation.

Rules:

```text
For product benefit questions: prefer description/features chunks.
For user experience questions: prefer review chunks.
For negative concern questions: include negative reviews if available.
For specification questions: prefer details chunks.
For general recommendation: include one metadata chunk and one review chunk.
```

Example evidence object:

```json
{
  "chunk_id": "B00YQ6X8EO_review_positive_0001",
  "chunk_type": "review_positive",
  "text": "Users mention that the product smells good and works well.",
  "source": "amazon_review"
}
```

---

## 13. Grounded LLM recommendation

The LLM receives:

```text
User query
Parsed query
Top ranked products
Selected evidence chunks
Known limitations such as missing price
```

The LLM must follow these rules:

```text
Use only retrieved product metadata and evidence chunks.
Do not invent product facts.
Do not claim medical or skin-care certainty.
Mention uncertainty when details are missing.
Return structured JSON.
```

Output schema:

```json
{
  "answer": "...",
  "recommended_products": [
    {
      "product_id": "...",
      "reason": "...",
      "evidence_chunk_ids": ["..."]
    }
  ],
  "limitations": ["..."]
}
```

---

## 14. API architecture

### 14.1 Health

```text
GET /api/health
```

Returns backend, database, and FAISS index status.

### 14.2 Products

```text
GET /api/products/{product_id}
GET /api/products/{product_id}/chunks
```

### 14.3 Search

```text
POST /api/search/text
POST /api/search/image
POST /api/search/multimodal
```

### 14.4 Recommendation

```text
POST /api/recommend
```

### 14.5 Evaluation

```text
POST /api/evaluate/retrieval
```

This endpoint can be optional. The main evaluation should still be runnable from script.

---

## 15. Frontend architecture

The frontend is built with React/Vite.

Recommended screens/components:

```text
SearchPage
ProductGrid
ProductCard
FilterSidebar
ImageUploadBox
ProductDetailModal
EvidencePanel
RecommendationPanel
SearchHistoryPanel
EvaluationDemoPage
```

### 15.1 Product card

Displays:

```text
Product image
Title
Brand
Category
Price if available
Rating
Final score
Match reasons
View evidence button
```

### 15.2 Evidence panel

Displays:

```text
Chunk type
Evidence text
Source
Why this evidence was selected
```

### 15.3 Recommendation panel

Displays:

```text
LLM answer
Recommended products
Grounded reasons
Limitations
```

---

## 16. Data preparation pipeline

```mermaid
graph TD
    A[Amazon Reviews 2023] --> B[Download subset]
    B --> C[Normalize products.csv]
    B --> D[Normalize reviews.csv]
    C --> E[Download product images]
    C --> F[Build product documents]
    D --> F
    F --> G[Build product_chunks.jsonl]
    C --> H[Import products to PostgreSQL]
    G --> I[Import chunks to PostgreSQL]
    E --> J[Build image_clip.faiss]
    C --> K[Build product_text.faiss]
    G --> L[Build chunk_text.faiss]
    C --> M[Generate eval_queries.csv]
    M --> N[Evaluate retrieval]
```

---

## 17. Evaluation architecture

Evaluation compares retrieval versions.

Modes:

```text
baseline_clip_faiss
product_text_faiss
hybrid_filter_vector
hybrid_filter_vector_rerank
chunk_rag_retrieval
```

Metrics:

```text
Recall@5
Recall@10
MRR
NDCG@10
Constraint Match Rate
Category Accuracy
Average Latency
```

Output files:

```text
data/processed/evaluation_report.json
data/processed/evaluation_summary.md
```

README should include a real evaluation table after running the script.

Example table format:

| Mode | Recall@5 | Recall@10 | MRR | NDCG@10 | Constraint Match | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CLIP + FAISS | TBD | TBD | TBD | TBD | TBD | TBD |
| Product Text FAISS | TBD | TBD | TBD | TBD | TBD | TBD |
| Hybrid Retrieval | TBD | TBD | TBD | TBD | TBD | TBD |
| Hybrid + Rerank | TBD | TBD | TBD | TBD | TBD | TBD |
| Chunk RAG Retrieval | TBD | TBD | TBD | TBD | TBD | TBD |

Do not fill this table with estimated numbers. Use real script output.

---

## 18. Logging and observability

Every search request should log:

```json
{
  "query": "hydrating product with positive reviews",
  "search_type": "text",
  "parsed_query": {},
  "retrieved_product_ids": ["..."],
  "retrieved_chunk_ids": ["..."],
  "latency_ms": 180
}
```

This helps debug:

```text
Bad queries
No-result queries
Slow retrieval
Wrong filter parsing
Weak evidence selection
```

---

## 19. Deployment architecture

Recommended Docker services:

```text
frontend
backend
postgres
```

FAISS index files are mounted from:

```text
data/indexes/
```

Images are mounted from:

```text
data/images/
```

Recommended command:

```bash
docker compose up --build
```

The application should be runnable without rebuilding the dataset every time. Dataset preparation and index building are separate offline steps.

---

## 20. Security and safety notes

- Do not store user IDs from Amazon reviews in the final chunks.
- Do not store personal buyer information from any optional localized dataset.
- Do not claim medical certainty for beauty/skincare products.
- If product facts are missing, say they are unavailable.
- Keep LLM output grounded in retrieved metadata and chunks.
- Do not depend on Shopee crawling for the main reproducible pipeline.

---

## 21. Final system flow

```text
Offline pipeline:
Amazon Reviews 2023
→ Filter subset
→ Normalize products/reviews
→ Download images
→ Build product chunks
→ Import database
→ Build FAISS indexes
→ Generate evaluation set
→ Run evaluation

Online pipeline:
User query/image
→ Query parsing
→ Metadata filtering
→ Product/image/chunk retrieval
→ Candidate fusion
→ Reranking
→ Evidence selection
→ Grounded LLM recommendation
→ Frontend product cards + explanation
```

---

## 22. What makes this architecture stronger than the original

Original backbone:

```text
CLIP embedding
FAISS vector search
PostgreSQL metadata lookup
React display
```

Upgraded architecture:

```text
Real-world Amazon dataset
Clean dataset preparation pipeline
Product image index
Product text index
Chunk evidence index
Hybrid metadata + vector retrieval
Reranking
Evidence-grounded LLM answer
Evaluation pipeline
Search logging
CV-ready documentation and demo
```

This turns the project from a basic retrieval demo into a realistic AI product search and recommendation system.
