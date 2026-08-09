"""
LangGraph RAG Pipeline
Nodes: query_rewrite → retrieve → grade → generate → image_link
State flows through the graph; each node enriches it.
"""
from __future__ import annotations
from typing import TypedDict, List, Optional, AsyncGenerator
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import json, re, os
from pathlib import Path

from app.core.config import settings


# ══════════════════════════════════════════
#  STATE SCHEMA
# ══════════════════════════════════════════
class RAGState(TypedDict):
    question: str
    rewritten_query: str
    context_docs: List[Document]
    relevant_images: List[dict]          # [{path, caption, page}]
    answer: str
    subject: str                         # physics | chemistry | maths | general
    language: str                        # en | hi | ta | te | kn | ml | bn | mr | gu
    class_level: int                     # 10 | 11 | 12
    model_name: str
    history: List[dict]                  # [{role, content}]
    retrieval_score: float
    needs_reretrieval: bool


# ══════════════════════════════════════════
#  SINGLETONS (lazy init)
# ══════════════════════════════════════════
_embeddings = None
_vectorstore = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    return _embeddings

def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            collection_name=settings.CHROMA_COLLECTION,
            embedding_function=get_embeddings(),
            persist_directory=settings.CHROMA_PERSIST_DIR,
        )
    return _vectorstore

def get_llm(model_name: str):
    return Ollama(
        base_url=settings.OLLAMA_BASE_URL,
        model=model_name,
        temperature=0.3,
        num_ctx=4096,
    )


# ══════════════════════════════════════════
#  SUBJECT DETECTION
# ══════════════════════════════════════════
SUBJECT_KEYWORDS = {
    "physics": ["force", "newton", "velocity", "acceleration", "energy", "momentum",
                "electric", "magnetic", "wave", "optics", "lens", "refraction",
                "thermodynamics", "current", "resistance", "circuit", "gravity",
                "nuclear", "radiation", "motion", "pressure", "fluid"],
    "chemistry": ["atom", "molecule", "bond", "reaction", "acid", "base", "salt",
                  "periodic", "element", "compound", "organic", "carbon", "hydrogen",
                  "oxidation", "reduction", "equilibrium", "mole", "concentration",
                  "polymer", "enzyme", "catalyst", "electrode", "electrolysis"],
    "maths": ["derivative", "integral", "limit", "function", "matrix", "vector",
              "probability", "trigonometry", "algebra", "geometry", "coordinate",
              "calculus", "differential", "equation", "polynomial", "sequence",
              "series", "logarithm", "exponential", "statistics", "permutation"],
}

def detect_subject(question: str, declared_subject: str) -> str:
    if declared_subject and declared_subject != "general":
        return declared_subject
    q = question.lower()
    scores = {subj: sum(1 for kw in kws if kw in q)
              for subj, kws in SUBJECT_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general"


# ══════════════════════════════════════════
#  NODE: QUERY REWRITE
# ══════════════════════════════════════════
async def node_query_rewrite(state: RAGState) -> RAGState:
    question = state["question"]
    history_text = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in state.get("history", [])[-4:]
    )
    rewrite_prompt = f"""You are a search query optimizer for educational content retrieval.
Given the conversation history and current question, rewrite the question as a clear, 
standalone search query optimized for NCERT textbook retrieval.
Include key technical terms, subject-specific vocabulary.
Return ONLY the rewritten query, nothing else.

History:
{history_text}

Question: {question}
Optimized Query:"""

    llm = get_llm(state["model_name"])
    rewritten = llm.invoke(rewrite_prompt).strip()

    subject = detect_subject(question, state.get("subject", "general"))

    return {
        **state,
        "rewritten_query": rewritten or question,
        "subject": subject,
    }


# ══════════════════════════════════════════
#  NODE: RETRIEVER
# ══════════════════════════════════════════
async def node_retrieve(state: RAGState) -> RAGState:
    vs = get_vectorstore()
    query = state["rewritten_query"]
    subject = state["subject"]
    class_level = state["class_level"]

    # Build metadata filter
    where_filter = {}
    if subject != "general":
        where_filter["subject"] = subject
    if class_level in (10, 11, 12):
        where_filter["class"] = str(class_level)

    try:
        if where_filter:
            docs_and_scores = vs.similarity_search_with_score(
                query,
                k=settings.TOP_K_CHUNKS,
                filter=where_filter
            )
        else:
            docs_and_scores = vs.similarity_search_with_score(query, k=settings.TOP_K_CHUNKS)
    except Exception:
        # fallback: no filter
        docs_and_scores = vs.similarity_search_with_score(query, k=settings.TOP_K_CHUNKS)

    docs = [d for d, _ in docs_and_scores]
    scores = [float(s) for _, s in docs_and_scores]
    avg_score = sum(scores) / len(scores) if scores else 0.0

    # Collect image references from doc metadata
    images = []
    seen_images = set()
    for doc in docs:
        meta = doc.metadata
        for img in meta.get("images", []):
            key = img.get("path", "")
            if key and key not in seen_images:
                seen_images.add(key)
                images.append(img)

    return {
        **state,
        "context_docs": docs,
        "relevant_images": images[:6],  # max 6 images per answer
        "retrieval_score": avg_score,
        "needs_reretrieval": avg_score > 1.2,  # Chroma distance: higher = less similar
    }


# ══════════════════════════════════════════
#  NODE: GRADER (relevance check)
# ══════════════════════════════════════════
async def node_grade(state: RAGState) -> RAGState:
    if not state["context_docs"] or state["needs_reretrieval"]:
        # Try broader retrieval without filters
        vs = get_vectorstore()
        docs = vs.similarity_search(state["question"], k=settings.TOP_K_CHUNKS)
        return {**state, "context_docs": docs, "needs_reretrieval": False}
    return state


# ══════════════════════════════════════════
#  LANGUAGE INSTRUCTION MAP
# ══════════════════════════════════════════
LANG_INSTRUCTIONS = {
    "en": "Respond in English.",
    "hi": "हिंदी में जवाब दें। Use Hindi script throughout.",
    "ta": "தமிழில் பதில் தாருங்கள். Use Tamil script throughout.",
    "te": "తెలుగులో సమాధానం ఇవ్వండి. Use Telugu script throughout.",
    "kn": "ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ. Use Kannada script throughout.",
    "ml": "മലയാളത്തിൽ ഉത്തരം നൽകൂ. Use Malayalam script throughout.",
    "bn": "বাংলায় উত্তর দিন। Use Bengali script throughout.",
    "mr": "मराठीत उत्तर द्या. Use Marathi script throughout.",
    "gu": "ગુજરાતીમાં જવાબ આપો. Use Gujarati script throughout.",
}

SUBJECT_PERSONAS = {
    "physics": "You are a brilliant Physics teacher who loves explaining forces, energy, and the laws of nature.",
    "chemistry": "You are an enthusiastic Chemistry teacher who makes atomic theory and reactions come alive.",
    "maths": "You are a patient Mathematics teacher who builds intuition step-by-step before showing formal proofs.",
    "general": "You are a knowledgeable Science and Mathematics teacher for Class 10-12 students.",
}


# ══════════════════════════════════════════
#  NODE: GENERATOR
# ══════════════════════════════════════════
async def node_generate(state: RAGState) -> RAGState:
    """Build the final prompt and call Ollama."""
    context_text = "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('source','NCERT')}, "
        f"Page {doc.metadata.get('page','?')}]\n{doc.page_content}"
        for doc in state["context_docs"]
    )

    lang_instr = LANG_INSTRUCTIONS.get(state["language"], LANG_INSTRUCTIONS["en"])
    persona = SUBJECT_PERSONAS.get(state["subject"], SUBJECT_PERSONAS["general"])
    history_text = "\n".join(
        f"{'Student' if m['role']=='user' else 'Teacher'}: {m['content']}"
        for m in state.get("history", [])[-6:]
    )

    system_prompt = f"""{persona}

You are teaching a Class {state['class_level']} student in India (CBSE/ICSE curriculum).
{lang_instr}

RESPONSE STRUCTURE — always follow this order:
1. CONCEPT: Brief, clear explanation of the core idea (2-4 sentences)
2. FORMULA: Write any relevant formulas using LaTeX notation — wrap in $$...$$
3. EXAMPLE: A fully worked numerical or descriptive example
4. REMEMBER: One key takeaway or exam tip
5. ENCOURAGEMENT: A warm, motivating closing line

RULES:
- Use LaTeX for ALL mathematical expressions (even simple ones like $F = ma$)
- Draw from the provided NCERT context when available
- If context is insufficient, use curriculum-accurate knowledge
- Keep explanations at Class {state['class_level']} depth
- Use analogies and real-world examples students will relate to

NCERT CONTEXT:
{context_text if context_text else 'No specific textbook context available — answer from curriculum knowledge.'}
"""

    user_msg = f"""Previous conversation:
{history_text}

Student question: {state['question']}"""

    llm = get_llm(state["model_name"])
    answer = llm.invoke(f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_msg}")

    return {**state, "answer": answer}


# ══════════════════════════════════════════
#  NODE: IMAGE LINKER
# ══════════════════════════════════════════
async def node_image_link(state: RAGState) -> RAGState:
    """
    Match images to sections of the answer.
    Returns images with a 'relevance_section' hint so the frontend
    can display the image next to the right paragraph.
    """
    answer = state["answer"]
    images = state["relevant_images"]

    if not images:
        return state

    # Simple heuristic: tag each image with which answer section it likely belongs to
    sections = ["concept", "formula", "example", "remember"]
    tagged_images = []
    for i, img in enumerate(images):
        caption = img.get("caption", "").lower()
        section = sections[i % len(sections)]
        for s in sections:
            if s in caption or any(kw in caption for kw in [img.get("alt","")]):
                section = s
                break
        tagged_images.append({**img, "relevance_section": section})

    return {**state, "relevant_images": tagged_images}


# ══════════════════════════════════════════
#  BUILD THE GRAPH
# ══════════════════════════════════════════
def build_rag_graph():
    workflow = StateGraph(RAGState)

    workflow.add_node("query_rewrite", node_query_rewrite)
    workflow.add_node("retrieve", node_retrieve)
    workflow.add_node("grade", node_grade)
    workflow.add_node("generate", node_generate)
    workflow.add_node("image_link", node_image_link)

    workflow.set_entry_point("query_rewrite")
    workflow.add_edge("query_rewrite", "retrieve")
    workflow.add_edge("retrieve", "grade")
    workflow.add_edge("grade", "generate")
    workflow.add_edge("generate", "image_link")
    workflow.add_edge("image_link", END)

    return workflow.compile()

# Singleton graph instance
_graph = None

def get_graph():
    global _graph
    if _graph is None:
        _graph = build_rag_graph()
    return _graph


# ══════════════════════════════════════════
#  STREAMING WRAPPER
# ══════════════════════════════════════════
async def stream_rag_response(
    question: str,
    model_name: str,
    subject: str,
    language: str,
    class_level: int,
    history: list,
) -> AsyncGenerator[str, None]:
    """
    Runs the LangGraph pipeline and then streams the answer token-by-token
    via Ollama's streaming API. Yields SSE-formatted JSON strings.
    """
    # First: run the full graph (retrieval, grading, image linking)
    graph = get_graph()
    initial_state: RAGState = {
        "question": question,
        "rewritten_query": question,
        "context_docs": [],
        "relevant_images": [],
        "answer": "",
        "subject": subject,
        "language": language,
        "class_level": class_level,
        "model_name": model_name,
        "history": history,
        "retrieval_score": 0.0,
        "needs_reretrieval": False,
    }

    final_state = await graph.ainvoke(initial_state)

    # Emit images first as a metadata chunk
    if final_state["relevant_images"]:
        yield f"data: {json.dumps({'type': 'images', 'images': final_state['relevant_images']})}\n\n"

    # Now stream the answer token-by-token from Ollama
    from langchain_community.llms import Ollama
    llm = Ollama(
        base_url=settings.OLLAMA_BASE_URL,
        model=model_name,
        streaming=True,
    )

    async for chunk in llm.astream(final_state["answer"]):
        yield f"data: {json.dumps({'type': 'token', 'text': chunk})}\n\n"

    yield f"data: {json.dumps({'type': 'done'})}\n\n"
