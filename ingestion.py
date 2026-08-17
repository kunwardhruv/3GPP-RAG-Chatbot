"""
ingestion.py — PDF → Chunks → FAISS + BM25 indexes
====================================================

Run this ONCE after placing 3GPP PDFs in docs/ folder.
Indexes are saved to disk — no need to re-run unless new PDFs added.

Pipeline:
  docs/*.pdf
      ↓ PyMuPDF (text + page number)
      ↓ 3GPP-aware chunking (section-based → word-based fallback)
      ↓ SentenceTransformer embeddings (384-dim)
      ↓ FAISS IndexFlatIP  →  faiss_index.bin
      ↓ BM25Okapi          →  bm25_index.pkl  (with chunks metadata)
"""

import os
import re
import pickle
import numpy as np
import fitz                          # PyMuPDF
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import config


# ─────────────────────────────────────────────────────────────
# STEP 1: PDF → Raw Pages
# ─────────────────────────────────────────────────────────────
def extract_pdf_pages(pdf_path: str) -> list[dict]:
    """
    PyMuPDF se har page ka text + metadata nikalo.

    Metadata kyun save karte hain?
    → "Page 47, Section 4.3.1 of TS 23.501" dikhana hai user ko
    → Source citation = hallucination ka proof
    → Interviewer verify kar sakta hai answer sahi hai ya nahi
    """
    doc   = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():                     # Empty pages skip
            pages.append({
                "text"  : text,
                "page"  : page_num,
                "source": os.path.basename(pdf_path)
            })
    doc.close()
    return pages


# ─────────────────────────────────────────────────────────────
# STEP 2: Pages → Chunks  (3GPP-aware)
# ─────────────────────────────────────────────────────────────
def chunk_3gpp_text(pages: list[dict]) -> list[dict]:
    """
    3GPP documents ki section structure pe split karo.

    3GPP heading patterns (examples):
      4.1       General
      4.1.1     Overview of 5G System Architecture
      4.1.1.1   Principles
      A.1       Annex A — Definitions
      B.2.1     Procedure description

    Kyun section-based better hai word-based se?
    → Ek section = ek coherent concept
    → LLM ko mixed/incomplete context nahi milta
    → Hallucination much lower hoti hai

    Fallback: Agar page mein sections nahi hain (tables, figures, annexes)
    → Word-based sliding window chunking
    """
    chunks    = []
    # Matches: "4.1", "4.1.1", "A.1", "B.2.1" followed by Title Case heading
    section_re = re.compile(
        r'\n(\d+(?:\.\d+)*|[A-Z]\.\d+(?:\.\d+)*)\s{1,6}([A-Z][^\n]{3,80})\n',
        re.MULTILINE
    )

    for page_data in pages:
        text    = page_data["text"]
        matches = list(section_re.finditer(text))

        if matches:
            # Section-based split
            for i, match in enumerate(matches):
                start = match.start()
                end   = matches[i + 1].start() if i + 1 < len(matches) else len(text)

                section_text = text[start:end].strip()
                section_id   = match.group(1)
                section_name = match.group(2).strip()

                if len(section_text) > 100:   # Too-short sections skip
                    chunks.append({
                        "text"   : section_text,
                        "section": f"{section_id} – {section_name}",
                        "page"   : page_data["page"],
                        "source" : page_data["source"]
                    })
        else:
            # Fallback: word-based sliding window
            words = text.split()
            step  = config.CHUNK_SIZE - config.CHUNK_OVERLAP
            for i in range(0, len(words), step):
                chunk_words = words[i : i + config.CHUNK_SIZE]
                chunk_text  = " ".join(chunk_words)
                if len(chunk_text) > 100:
                    chunks.append({
                        "text"   : chunk_text,
                        "section": "General Content",
                        "page"   : page_data["page"],
                        "source" : page_data["source"]
                    })

    return chunks


# ─────────────────────────────────────────────────────────────
# STEP 3: FAISS Index (Semantic / Dense)
# ─────────────────────────────────────────────────────────────
def build_faiss_index(chunks: list[dict], model: SentenceTransformer):
    """
    Chunks → Embeddings → FAISS IndexFlatIP

    IndexFlatIP kyun (Inner Product)?
    → L2-normalized vectors pe Inner Product = Cosine Similarity
    → Cosine similarity meaning-based match karta hai
    → "5G architecture" query → "NR system design" chunk match hoga
      even though exact words different hain

    IndexFlatL2 kyun nahi?
    → L2 = Euclidean distance = magnitude-sensitive
    → Cosine is better for text similarity
    """
    print("  🔢 Embeddings bana raha hun (ye thoda time lega)...")
    texts      = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32,
        normalize_embeddings=True   # Normalize for cosine similarity
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    dim   = embeddings.shape[1]      # 384 for all-MiniLM-L6-v2
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    print(f"  ✅ FAISS index ready: {index.ntotal} vectors")
    return index


# ─────────────────────────────────────────────────────────────
# STEP 4: BM25 Index (Keyword / Sparse)
# ─────────────────────────────────────────────────────────────
def build_bm25_index(chunks: list[dict]) -> BM25Okapi:
    """
    BM25 = Best Match 25 — classic keyword search algorithm.

    Kyun BM25 bhi chahiye agar FAISS hai?
    ─────────────────────────────────────────────────────────
    FAISS (dense) ki weakness:
      Query: "What is AMF?"
      FAISS might match: "core network functions" (semantically similar)
      But misses the exact chunk that says "AMF = Access and Mobility Function"

    BM25 (sparse) ki strength:
      Exact term "AMF" → directly finds chunks containing "AMF"
      3GPP mein 100s of abbreviations hain: AMF, SMF, UPF, PCF, AUSF, UDM...
      BM25 inhe exactly match karta hai

    Combined → best of both worlds via RRF
    """
    tokenized = [c["text"].lower().split() for c in chunks]
    bm25      = BM25Okapi(tokenized)
    print(f"  ✅ BM25 index ready: {len(chunks)} documents")
    return bm25


# ─────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────
def ingest_documents(docs_folder: str = config.DOCS_PATH) -> int:
    print("\n" + "="*55)
    print("  3GPP RAG — Document Ingestion Pipeline")
    print("="*55 + "\n")

    # Collect PDFs
    if not os.path.exists(docs_folder):
        raise FileNotFoundError(f"'docs/' folder nahi mili. Banao aur 3GPP PDFs daalo.")

    pdf_files = sorted([f for f in os.listdir(docs_folder) if f.lower().endswith(".pdf")])
    if not pdf_files:
        raise FileNotFoundError(f"'docs/' folder mein koi PDF nahi hai.")

    print(f"📂 Found {len(pdf_files)} PDF(s):")
    for f in pdf_files:
        print(f"   • {f}")
    print()

    # Extract + Chunk
    all_chunks = []
    for pdf_file in pdf_files:
        path = os.path.join(docs_folder, pdf_file)
        print(f"📄 Processing: {pdf_file}")
        pages  = extract_pdf_pages(path)
        chunks = chunk_3gpp_text(pages)
        all_chunks.extend(chunks)
        print(f"   → {len(pages)} pages extracted, {len(chunks)} chunks created\n")

    print(f"📊 Total chunks across all documents: {len(all_chunks)}\n")

    # Embedding model
    print("🤖 Loading embedding model...")
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    print(f"   Model: {config.EMBEDDING_MODEL}\n")

    # Build + Save FAISS
    print("📐 Building FAISS index (semantic search)...")
    faiss_index = build_faiss_index(all_chunks, model)
    faiss.write_index(faiss_index, config.FAISS_INDEX_PATH)
    print(f"   Saved → {config.FAISS_INDEX_PATH}\n")

    # Build + Save BM25
    print("📝 Building BM25 index (keyword search)...")
    bm25 = build_bm25_index(all_chunks)
    with open(config.BM25_INDEX_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": all_chunks}, f)
    print(f"   Saved → {config.BM25_INDEX_PATH}\n")

    print("="*55)
    print(f"  ✅ Ingestion complete! {len(all_chunks)} chunks indexed.")
    print("="*55 + "\n")
    return len(all_chunks)


if __name__ == "__main__":
    n = ingest_documents()
    print(f"Run 'streamlit run app.py' to start the chatbot.")
