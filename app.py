"""
app.py — Streamlit UI for 3GPP RAG Chatbot
===========================================

Features:
  • Auto-loads indexes on startup if they exist
  • Sidebar: Build index, view anti-hallucination layers
  • Chat interface with source citations per answer
  • RRF score + confidence badge per response
  • Sample questions for quick testing
"""

import os
import streamlit as st

from ingestion import ingest_documents
from retrieval  import load_indexes, hybrid_search, is_relevant
from llm        import generate_answer
import config


# ─────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="3GPP RAG Chatbot",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────────────────────
defaults = {
    "indexes_loaded": False,
    "chat_history"  : [],
    "faiss_idx"     : None,
    "bm25"          : None,
    "chunks"        : None,
    "embed_model"   : None,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ─────────────────────────────────────────────────────────────
# Auto-load indexes on startup
# ─────────────────────────────────────────────────────────────
if (not st.session_state.indexes_loaded
        and os.path.exists(config.FAISS_INDEX_PATH)
        and os.path.exists(config.BM25_INDEX_PATH)):
    with st.spinner("⚙️ Loading indexes..."):
        try:
            fi, bm25, chunks, model = load_indexes()
            st.session_state.faiss_idx      = fi
            st.session_state.bm25           = bm25
            st.session_state.chunks         = chunks
            st.session_state.embed_model    = model
            st.session_state.indexes_loaded = True
        except Exception as e:
            st.error(f"Index load failed: {e}")


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📡 3GPP RAG Chatbot")
    st.caption("Near-zero hallucination | Hybrid Retrieval (FAISS + BM25 + RRF)")

    st.divider()

    # ── Index Management ──────────────────────────────────────
    st.subheader("⚙️ Index Management")

    if st.session_state.indexes_loaded:
        st.success(f"✅ Index loaded — {len(st.session_state.chunks):,} chunks")
    else:
        st.warning("⚠️ No index found.")
        st.caption("Add 3GPP PDFs to `docs/` folder and click **Build Index**.")

    st.caption("Place 3GPP PDFs (e.g. TS 23.501, TS 38.300) in the `docs/` folder.")

    if st.button("🔄 Build / Rebuild Index", type="primary", use_container_width=True):
        with st.spinner("Ingesting documents... (this may take a few minutes)"):
            try:
                count = ingest_documents()
                fi, bm25, chunks, model = load_indexes()
                st.session_state.faiss_idx      = fi
                st.session_state.bm25           = bm25
                st.session_state.chunks         = chunks
                st.session_state.embed_model    = model
                st.session_state.indexes_loaded = True
                st.success(f"✅ {count:,} chunks indexed!")
                st.rerun()
            except FileNotFoundError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

    st.divider()

    # ── Anti-Hallucination Layers ─────────────────────────────
    st.subheader("🛡️ Anti-Hallucination Stack")
    st.markdown("""
**Layer 1 — Hybrid Retrieval**
FAISS (semantic) + BM25 (keyword)
combined via RRF fusion

**Layer 2 — Relevance Gate**
RRF score < 0.008 → auto "Not Found"
LLM is never called

**Layer 3 — Strict System Prompt**
LLM forbidden from using
any outside knowledge

**Layer 4 — Temperature = 0**
Fully deterministic output,
zero creative generation

**Layer 5 — Source Citations**
Every answer must cite
[Source N] = Section + Page
""")

    st.divider()

    # ── Sample Questions ──────────────────────────────────────
    st.subheader("💡 Sample Questions")
    sample_qs = [
        "What is the role of AMF in 5G architecture?",
        "Explain the N1 interface in 5G NR.",
        "What is the difference between SMF and UPF?",
        "Describe the 5G System Architecture principles.",
        "What is a PDU Session in 3GPP?",
        "How does handover work in NR?",
    ]
    for q in sample_qs:
        if st.button(q, use_container_width=True, disabled=not st.session_state.indexes_loaded):
            st.session_state["pending_query"] = q
            st.rerun()

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# ─────────────────────────────────────────────────────────────
# Main Chat Area
# ─────────────────────────────────────────────────────────────
st.header("💬 Chat with 3GPP Standards Documentation")

if not st.session_state.indexes_loaded:
    st.info(
        "👈 **Getting Started:**\n\n"
        "1. Place 3GPP PDF files in the `docs/` folder\n"
        "   (e.g. TS 23.501, TS 38.300 from 3gpp.org)\n"
        "2. Click **Build / Rebuild Index** in the sidebar\n"
        "3. Start asking questions!"
    )


def render_sources(sources: list[dict], confidence: str):
    """Source citations ko expander mein dikhao."""
    if not sources:
        return
    badge = "🟢 HIGH" if confidence == "HIGH" else "🟡 LOW"
    with st.expander(f"📎 {len(sources)} source(s) · Confidence: {badge}"):
        for src in sources:
            st.markdown(
                f"**{src['label']}** &nbsp;|&nbsp; "
                f"`{src['file']}` &nbsp;|&nbsp; "
                f"Section: _{src['section']}_ &nbsp;|&nbsp; "
                f"Page **{src['page']}** &nbsp;|&nbsp; "
                f"RRF Score: `{src['score']}`"
            )


# Render existing chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []), msg.get("confidence", "LOW"))


# ─────────────────────────────────────────────────────────────
# Handle pending query (from sidebar sample buttons)
# ─────────────────────────────────────────────────────────────
pending = st.session_state.pop("pending_query", None)


# ─────────────────────────────────────────────────────────────
# Chat Input
# ─────────────────────────────────────────────────────────────
user_query = st.chat_input(
    placeholder="Ask about 3GPP standards (e.g., What is the role of AMF in 5G?)",
    disabled=not st.session_state.indexes_loaded
) or pending

if user_query:
    # Display user message
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching 3GPP documentation..."):
            retrieved = hybrid_search(
                user_query,
                st.session_state.faiss_idx,
                st.session_state.bm25,
                st.session_state.chunks,
                st.session_state.embed_model
            )
            relevant = is_relevant(retrieved)
            result   = generate_answer(user_query, retrieved, relevant)

        st.markdown(result["answer"])
        render_sources(result["sources"], result["confidence"])

    # Save to history
    st.session_state.chat_history.append({
        "role"      : "assistant",
        "content"   : result["answer"],
        "sources"   : result["sources"],
        "confidence": result["confidence"]
    })
