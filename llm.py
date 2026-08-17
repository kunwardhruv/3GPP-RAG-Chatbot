"""
llm.py — Groq LLM Wrapper with Anti-Hallucination Guards
=========================================================

Anti-Hallucination Layers implemented here:
  Layer 1 → Relevance Gate (in retrieval.py) — don't call LLM at all
  Layer 2 → Strict System Prompt — explicit rules to ONLY use context
  Layer 3 → Temperature = 0 — deterministic, no creative generation
  Layer 4 → Source citation requirement — LLM must cite [Source N]
  Layer 5 → Post-response confidence check — detect self-doubt phrases
"""

from groq import Groq
import config

client = Groq(api_key=config.GROQ_API_KEY)


# ─────────────────────────────────────────────────────────────
# System Prompt — The Core Anti-Hallucination Guard
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a precise technical assistant specializing in 3GPP telecommunications standards documentation.

STRICT OPERATIONAL RULES — MUST FOLLOW WITHOUT EXCEPTION:

1. CONTEXT ONLY: Answer exclusively using information from the provided context. Do NOT use your training data, general knowledge, or make any inferences beyond what is explicitly stated in the context.

2. NOT FOUND RESPONSE: If the answer is not clearly present in the context, respond with exactly:
   "This information is not available in the provided 3GPP documentation. Please ensure the relevant specification (e.g., TS 23.501, TS 38.300) is loaded."

3. MANDATORY CITATIONS: Every factual claim must be followed by its source in the format [Source N], where N corresponds to the numbered source in the context.

4. EXACT TERMINOLOGY: Use 3GPP technical terms exactly as they appear in the context. Do not paraphrase abbreviations (AMF, SMF, UPF, PCF, AUSF, etc.).

5. PARTIAL CONTEXT: If context is incomplete or ambiguous, explicitly state "Based on the available context..." and describe what is and is not covered.

6. NO INFERENCE: Do not extrapolate, estimate, or combine information in ways not explicitly stated in the documentation.

7. NO FABRICATION: Never generate specification numbers, clause references, or technical values not present in the context.

Violating any rule above produces hallucinations, which is strictly unacceptable for standards documentation."""


# ─────────────────────────────────────────────────────────────
# Build Context String for LLM
# ─────────────────────────────────────────────────────────────
def build_context_string(chunks: list[dict]) -> tuple[str, list[dict]]:
    """
    Chunks ko numbered [Source N] format mein convert karo.

    Kyun numbered sources?
    → LLM ko easy reference point milta hai
    → "[Source 2]" bolna easy hai vs full citation
    → UI mein sources expandable section mein dikhate hain
    → User verify kar sakta hai answer sahi hai ya nahi

    Returns:
        context_str : LLM ke liye formatted context
        sources     : UI display ke liye list of dicts
    """
    context_parts = []
    sources       = []

    for i, chunk in enumerate(chunks, start=1):
        header = (
            f"[Source {i}: {chunk['source']} | "
            f"Section: {chunk.get('section', 'N/A')} | "
            f"Page {chunk['page']}]"
        )
        context_parts.append(f"{header}\n{chunk['text']}")

        sources.append({
            "label"  : f"Source {i}",
            "file"   : chunk["source"],
            "section": chunk.get("section", "N/A"),
            "page"   : chunk["page"],
            "score"  : chunk.get("rrf_score", 0.0)
        })

    context_str = "\n\n" + ("─" * 60) + "\n\n".join(context_parts)
    return context_str, sources


# ─────────────────────────────────────────────────────────────
# Generate Answer
# ─────────────────────────────────────────────────────────────
def generate_answer(query: str, chunks: list[dict], relevant: bool) -> dict:
    """
    Final answer generate karo.

    Parameters:
        query    : User ka question
        chunks   : Retrieved context chunks (from hybrid_search)
        relevant : Boolean from is_relevant() gate

    Returns:
        {
            "answer"     : str   — LLM response or not-found message,
            "sources"    : list  — source citation dicts for UI,
            "confidence" : str   — "HIGH" or "LOW"
        }
    """

    # ── HALLUCINATION GATE ─────────────────────────────────────
    # Layer 1: Relevance check already done in retrieval.py
    # Here we act on it — don't even call LLM
    if not relevant:
        return {
            "answer": (
                "❌ **Not found in the loaded 3GPP documentation.**\n\n"
                "The query did not match any relevant content in the indexed specifications. "
                "Possible reasons:\n"
                "- The relevant 3GPP spec (e.g. TS 23.501, TS 38.300) may not be in `docs/`\n"
                "- Try rephrasing using exact 3GPP terminology\n"
                "- Check that the index is built with `python ingestion.py`"
            ),
            "sources"   : [],
            "confidence": "LOW"
        }
    # ────────────────────────────────────────────────────────────

    context_str, sources = build_context_string(chunks)

    user_message = f"""3GPP Documentation Context:
{context_str}

{"=" * 60}

Question: {query}

Instructions: Answer strictly from the context above. Cite [Source N] for every claim. If the answer is not in the context, say so explicitly."""

    # ── LLM Call ──────────────────────────────────────────────
    # Temperature=0: Deterministic output, zero creative generation
    # This is Layer 3 of anti-hallucination
    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message}
        ],
        temperature=config.TEMPERATURE,   # 0.0 = fully deterministic
        max_tokens=1024
    )

    answer = response.choices[0].message.content

    # ── Post-response confidence check ────────────────────────
    # Layer 5: Detect if LLM itself says it doesn't know
    not_found_phrases = [
        "not available in", "not found in", "not mentioned",
        "not in the context", "cannot find", "no information",
        "not provided", "not specified", "not explicitly"
    ]
    is_low_confidence = any(phrase in answer.lower() for phrase in not_found_phrases)
    confidence = "LOW" if is_low_confidence else "HIGH"

    return {
        "answer"    : answer,
        "sources"   : sources,
        "confidence": confidence
    }
