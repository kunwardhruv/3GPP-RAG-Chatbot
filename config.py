"""
config.py — All settings in one place.
.env file mein sirf GROQ_API_KEY daalo.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM ───────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")    
GROQ_MODEL = "openai/gpt-oss-120b"

# Temperature 0 = deterministic output = no creative hallucination
TEMPERATURE  = 0.0

# ── Embeddings ────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# 384-dimensional vectors, free, runs locally, no API needed

# ── Chunking ──────────────────────────────────────────────────
CHUNK_SIZE    = 500   # words per chunk (fallback mode)
CHUNK_OVERLAP = 50    # overlap between consecutive chunks

# ── Retrieval ─────────────────────────────────────────────────
TOP_K_FAISS = 10   # FAISS se kitne candidates lo
TOP_K_BM25  = 10   # BM25 se kitne candidates lo
TOP_K_FINAL = 5    # RRF ke baad final kitne chunks LLM ko do

# Anti-hallucination gate:
# RRF score agar is threshold se neeche hai → "Not found" return karo
# LLM ko call bhi mat karo
# RRF max possible (rank 1 dono mein) ≈ 0.032
# Agar 0.008 se bhi kam → document mein relevant content nahi hai
RELEVANCE_THRESHOLD = 0.008

# ── Paths ─────────────────────────────────────────────────────
DOCS_PATH       = "docs/"
FAISS_INDEX_PATH = "faiss_index.bin"
BM25_INDEX_PATH  = "bm25_index.pkl"
