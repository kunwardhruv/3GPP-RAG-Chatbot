"""
retrieval.py — Hybrid Search Engine (FAISS + BM25 + RRF)
=========================================================

Query → FAISS semantic search
     → BM25 keyword search
     → RRF fusion (combines both rank lists)
     → Top K final chunks
     → Relevance gate (anti-hallucination check)

RRF Formula:
  score(doc) = Σ  1 / (k + rank_i)
  k = 60  (standard constant from RRF paper, 2009)

  Intuition:
    Doc in FAISS rank 1 + BM25 rank 1  →  ~0.032  (high)
    Doc only in FAISS rank 1            →  ~0.016  (medium)
    Doc only in BM25 rank 5             →  ~0.015  (medium)
    Doc not in either top-10            →   0.000  (not retrieved)
"""

import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import config


# ─────────────────────────────────────────────────────────────
# Load Indexes from Disk
# ─────────────────────────────────────────────────────────────
def load_indexes() -> tuple:
    """
    Saved indexes aur embedding model memory mein load karo.

    Returns: (faiss_index, bm25, chunks, embedding_model)

    Chunks kyun bhi save kiya?
    → FAISS sirf vectors store karta hai, text nahi
    → Chunks list mein text + section + page + source hai
    → Index (chunk position) se actual chunk nikalna ho toh yahi chahiye
    """
    faiss_index = faiss.read_index(config.FAISS_INDEX_PATH)

    with open(config.BM25_INDEX_PATH, "rb") as f:
        data = pickle.load(f)

    bm25   = data["bm25"]
    chunks = data["chunks"]
    model  = SentenceTransformer(config.EMBEDDING_MODEL)

    return faiss_index, bm25, chunks, model


# ─────────────────────────────────────────────────────────────
# FAISS Search — Semantic / Dense
# ─────────────────────────────────────────────────────────────
def faiss_search(
    query: str,
    faiss_index,
    model: SentenceTransformer,
    k: int = config.TOP_K_FAISS
) -> list[tuple[int, float]]:
    """
    Query → embed → FAISS mein nearest neighbors dhundo.

    Steps:
    1. Query text → 384-dim embedding (same model as ingestion)
    2. L2 normalize (consistency ke liye)
    3. FAISS.search() → top-k chunk indices + similarity scores

    Consistency kyun critical hai?
    → Ingestion mein all-MiniLM-L6-v2 use kiya
    → Retrieval mein bhi wahi model use karna padega
    → Different model → different vector space → garbage results

    Returns: [(chunk_index, similarity_score), ...] sorted desc
    """
    q_emb = model.encode([query], normalize_embeddings=True)
    q_emb = np.array(q_emb, dtype=np.float32)

    scores, indices = faiss_index.search(q_emb, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:                 # -1 = FAISS found nothing
            results.append((int(idx), float(score)))

    return results                   # Already sorted by FAISS (desc)


# ─────────────────────────────────────────────────────────────
# BM25 Search — Keyword / Sparse
# ─────────────────────────────────────────────────────────────
def bm25_search(
    query: str,
    bm25: object,
    k: int = config.TOP_K_BM25
) -> list[tuple[int, float]]:
    """
    Query words ke against BM25 scores compute karo.

    BM25Okapi formula:
      score(D, Q) = Σ IDF(qi) × [tf(qi,D) × (k1+1)] / [tf(qi,D) + k1×(1-b+b×|D|/avgdl)]

      IDF   = Inverse Document Frequency (rare words = higher weight)
      tf    = Term Frequency in document
      k1=1.5, b=0.75 (Okapi defaults)

    3GPP ke liye critical:
      "AMF" = rare, specific term → high IDF → exact match pe high score
      "the" = common word → low IDF → ignored effectively

    Returns: [(chunk_index, bm25_score), ...] sorted desc, score > 0 only
    """
    tokenized = query.lower().split()
    scores    = bm25.get_scores(tokenized)

    top_indices = np.argsort(scores)[::-1][:k]
    results = [
        (int(idx), float(scores[idx]))
        for idx in top_indices
        if scores[idx] > 0           # Zero score = query terms not present
    ]
    return results


# ─────────────────────────────────────────────────────────────
# RRF — Reciprocal Rank Fusion
# ─────────────────────────────────────────────────────────────
def reciprocal_rank_fusion(
    faiss_results: list[tuple[int, float]],
    bm25_results:  list[tuple[int, float]],
    k: int = 60
) -> list[tuple[int, float]]:
    """
    Dono rank lists ko ek unified score mein merge karo.

    Kyun raw scores directly add nahi karte?
    → FAISS score range: 0.0 to 1.0 (cosine similarity)
    → BM25 score range: 0.0 to ~25.0 (tf-idf based)
    → Direct addition → BM25 dominate karega (bigger numbers)
    → RRF rank-based hai — scale-independent
    → Rank 1 se Rank 1 compare hota hai, not 0.9 vs 18.3

    k=60 kyun?
    → RRF paper (Cormack et al., 2009) mein experimentally proven
    → High-ranked docs ko excessive weight se bachata hai
    → Robust across different retrieval systems

    Returns: [(chunk_index, rrf_score), ...] top TOP_K_FINAL
    """
    rrf_scores: dict[int, float] = {}

    for rank, (chunk_idx, _) in enumerate(faiss_results):
        rrf_scores.setdefault(chunk_idx, 0.0)
        rrf_scores[chunk_idx] += 1.0 / (k + rank + 1)

    for rank, (chunk_idx, _) in enumerate(bm25_results):
        rrf_scores.setdefault(chunk_idx, 0.0)
        rrf_scores[chunk_idx] += 1.0 / (k + rank + 1)

    sorted_results = sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )
    return sorted_results[:config.TOP_K_FINAL]


# ─────────────────────────────────────────────────────────────
# Main Hybrid Search
# ─────────────────────────────────────────────────────────────
def hybrid_search(
    query: str,
    faiss_index,
    bm25,
    chunks: list[dict],
    model: SentenceTransformer
) -> list[dict]:
    """
    Full hybrid retrieval pipeline.

    Returns: list of chunk dicts, rrf_score added, sorted by relevance.
    """
    faiss_res = faiss_search(query, faiss_index, model)
    bm25_res  = bm25_search(query, bm25)
    fused     = reciprocal_rank_fusion(faiss_res, bm25_res)

    retrieved = []
    for chunk_idx, rrf_score in fused:
        chunk             = chunks[chunk_idx].copy()
        chunk["rrf_score"] = round(rrf_score, 6)
        retrieved.append(chunk)

    return retrieved


# ─────────────────────────────────────────────────────────────
# Relevance Gate — Anti-Hallucination Layer #1
# ─────────────────────────────────────────────────────────────
def is_relevant(retrieved_chunks: list[dict]) -> bool:
    """
    CRITICAL: Agar context relevant nahi hai → LLM ko call hi mat karo.

    Yeh single check hallucination drastically reduce karta hai.

    Logic:
    → Top chunk ka RRF score check karo
    → Agar RELEVANCE_THRESHOLD (0.008) se kam hai
      → Matlab query ke liye document mein kuch nahi hai
      → LLM apni training se answer dega → HALLUCINATION
      → "Not found" directly return karo

    Threshold 0.008 kyun?
    → RRF max possible ≈ 0.032 (rank 1 in both FAISS and BM25)
    → 0.008 = roughly rank 8 in one list
    → Below this = very weak match = don't trust
    """
    if not retrieved_chunks:
        return False
    return retrieved_chunks[0]["rrf_score"] >= config.RELEVANCE_THRESHOLD
