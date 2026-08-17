# 📡 3GPP RAG Chatbot — Near-Zero Hallucination

> A production-ready AI chatbot for querying **3GPP Telecommunications Standards** documentation, built from scratch using a **Hybrid RAG architecture** with 5 stacked anti-hallucination layers.
> 
> No LangChain. No magic wrappers. Pure retrieval engineering.

---

## 🖥️ Demo

**Query:** *"Explain the N1 interface in 5G NR."*

**Answer (with source citations):**

> The N1 reference point is the interface used for NAS (Non-Access Stratum) signalling between the user equipment (or a 5G-RG/FN-RG) and the Access and Mobility Management Function (AMF) in the 5G Core Control Plane.
> - When a UE accesses the 5G Core over a non-3GPP access, it must use the N1 reference point to carry NAS signalling with the AMF after registration **[Source 4]**.
> - If a UE is simultaneously connected via NG-RAN and a non-3GPP access, two separate N1 instances are created **[Source 4]**.

**Sources cited:** 5 sources | Confidence: 🟢 HIGH | Top RRF Score: `0.032018`  
**Source 1:** `pdf.pdf` | Section: *4.2.8.4 – Architecture Reference Model for Wireline Access network* | Page **70**

---

## 🏗️ Architecture

```
3GPP PDFs (docs/)
      ↓
  PyMuPDF — Text Extraction + Page Metadata
      ↓
  3GPP-aware Chunking
  (Section regex: "4.1.1 Title" → Word-based fallback)
      ↓
  ┌──────────────────────────────────────────┐
  │  FAISS IndexFlatIP  (Semantic Search)   │  ← Meaning-based match
  │  BM25 Okapi         (Keyword Search)    │  ← Exact term match (AMF, SMF, UPF)
  └─────────────────┬────────────────────────┘
                    ↓
        RRF Fusion (Reciprocal Rank Fusion, k=60)
        Rank-based combination — scale independent
                    ↓
        Relevance Gate
        RRF score < 0.008 → "Not Found" — LLM never called
                    ↓
        Groq LLM (openai/gpt-oss-120b)
        Temperature=0 | Strict System Prompt | [Source N] citations
                    ↓
        Answer + Section + Page + RRF Score per source
```

---

## 🛡️ Anti-Hallucination Stack (5 Layers)

| Layer | Technique | What it prevents |
|-------|-----------|-----------------|
| **1** | Hybrid Retrieval — FAISS + BM25 + RRF | Missed context due to single retriever weakness |
| **2** | Relevance Gate (RRF threshold = 0.008) | LLM answering from training data when docs don't have it |
| **3** | Strict System Prompt | LLM using outside knowledge or making inferences |
| **4** | Temperature = 0 | Creative / random generation |
| **5** | Mandatory [Source N] citations | Unverifiable claims — every answer is traceable to Section + Page |

---

## 🛠️ Tech Stack

| Component | Tool | Why this, not alternatives |
|-----------|------|---------------------------|
| PDF Extraction | **PyMuPDF** | Fastest, preserves 3GPP table structure |
| Embeddings | **all-MiniLM-L6-v2** | Free, local, 384-dim, no API needed |
| Vector Search | **FAISS IndexFlatIP** | Cosine similarity after L2 normalize — better than L2 for text |
| Keyword Search | **BM25Okapi** | IDF-weighted exact match — critical for 3GPP abbreviations |
| Fusion | **RRF (k=60)** | Scale-independent — FAISS (0–1) and BM25 (0–25) can't be directly summed |
| LLM | **Groq openai/gpt-oss-120b** | Fast inference, free tier |
| UI | **Streamlit** | Quick, clean, no frontend overhead |
| **No LangChain** | — | Demonstrates understanding of retrieval internals |

---

## 📂 Project Structure

```
3gpp-rag-chatbot/
├── docs/             ← Place 3GPP PDFs here (TS 23.501, TS 38.300, etc.)
├── app.py            ← Streamlit UI — chat interface + source citations
├── ingestion.py      ← PDF → chunks → FAISS index + BM25 index
├── retrieval.py      ← Hybrid search + RRF fusion + Relevance gate
├── llm.py            ← Groq LLM wrapper + anti-hallucination prompt
├── config.py         ← All settings (model, thresholds, paths)
├── requirements.txt
├── .env.example      ← Copy to .env and add GROQ_API_KEY
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/<your-username>/3gpp-rag-chatbot
cd 3gpp-rag-chatbot
pip install -r requirements.txt
```

### 2. Set API Key
```bash
cp .env.example .env
# Open .env → add your GROQ_API_KEY
# Free key at: https://console.groq.com
```

### 3. Add 3GPP Documents
Download PDFs from [3gpp.org](https://www.3gpp.org/ftp/Specs/archive/) and place in `docs/`:
- `TS 23.501` — 5G System Architecture
- `TS 38.300` — NR Overall Description

### 4. Build Index *(run once, or when new PDFs added)*
```bash
python ingestion.py
```

### 5. Launch
```bash
streamlit run app.py
```

---

## 💬 Example Questions

| Question | Expected behaviour |
|----------|-------------------|
| *"What is the role of AMF in 5G architecture?"* | Detailed answer with section citations |
| *"Explain the N1 and N2 interfaces."* | Answer from TS 23.501 architecture section |
| *"What is the difference between SMF and UPF?"* | Bullet-wise comparison with sources |
| *"What is the capital of France?"* | ❌ "Not found in documentation" — hallucination blocked |
| *"What is pizza?"* | ❌ "Not found in documentation" — hallucination blocked |

---

## 📖 Why Hybrid Retrieval?

### The Problem with Single Retriever

| Retriever | Strength | Weakness |
|-----------|----------|----------|
| FAISS (dense) | Finds semantically similar content | Misses exact terms — "AMF" → "core function" ❌ |
| BM25 (sparse) | Exact keyword match | Misses paraphrased content |

**Example:**  
Query: *"What is AMF?"*
- FAISS might return: *"core network functions overview"* (semantically close, but not the AMF definition)
- BM25 directly returns: *"AMF = Access and Mobility Management Function"*

**Hybrid = best of both.**

### How RRF Combines Them

```
RRF_score(doc) = 1/(60 + faiss_rank) + 1/(60 + bm25_rank)

Example:
  Doc A: FAISS rank 1 + BM25 rank 1 → 1/61 + 1/61 = 0.0328  ✅ Both agree — highest score
  Doc B: FAISS rank 1 only           → 1/61 + 0    = 0.0164  Medium
  Doc C: BM25 rank 1 only            → 0    + 1/61 = 0.0164  Medium
  Doc D: Neither top-10              → 0.000                  ❌ Below gate threshold

k=60: Standard constant from RRF paper (Cormack et al., 2009)
      Prevents top-ranked docs from dominating excessively.
```

---

## 👨‍💻 Built By

**Dhruv Singh**  
B.Tech AI & Data Science — GGSIPU Delhi (2022–2026)  
📧 kunwarrdhruv@gmail.com  
🔗 [GitHub](https://github.com/kunwardhruv) | [Portfolio](https://portfolio-singh-mu-53.vercel.app)

---

*Submitted as part of GET assignment — Graduate Engineer Trainee*