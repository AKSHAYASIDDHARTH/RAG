import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline

# ==============================
# CONFIG
# ==============================

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
SUMMARIZATION_MODEL = "facebook/bart-large-cnn"

TOP_K = 10
RERANK_TOP_K = 3

# ==============================
# LOAD MODELS
# ==============================

@st.cache_resource
def load_models():
    embed_model = SentenceTransformer(EMBED_MODEL)
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
    summarizer = pipeline("text-generation", model=SUMMARIZATION_MODEL)
    return embed_model, cross_encoder, summarizer

embed_model, cross_encoder, summarizer = load_models()

# ==============================
# SAMPLE KNOWLEDGE BASE
# ==============================

documents = [
    "Machine learning is a subset of artificial intelligence.",
    "Deep learning uses neural networks with many layers.",
    "FAISS is a library for efficient similarity search.",
    "Cross-encoders jointly encode query and document.",
    "Bi-encoders encode query and documents separately.",
    "Transformers use attention mechanisms.",
    "RAG stands for Retrieval Augmented Generation.",
    "MRR is Mean Reciprocal Rank evaluation metric.",
    "BERT is a bidirectional transformer model.",
    "Summarization reduces long context into shorter form."
]

# ==============================
# BUILD FAISS INDEX
# ==============================

@st.cache_resource
def build_index(docs):
    embeddings = embed_model.encode(docs)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index, embeddings

index, doc_embeddings = build_index(documents)

# ==============================
# MEMORY STORAGE
# ==============================

if "memory_texts" not in st.session_state:
    st.session_state.memory_texts = []

if "memory_index" not in st.session_state:
    st.session_state.memory_index = None

def update_memory(query):
    st.session_state.memory_texts.append(query)
    mem_embeddings = embed_model.encode(st.session_state.memory_texts)

    dim = mem_embeddings.shape[1]
    mem_index = faiss.IndexFlatL2(dim)
    mem_index.add(np.array(mem_embeddings))

    st.session_state.memory_index = mem_index

def retrieve_memory(query, top_k=2):
    if st.session_state.memory_index is None:
        return []

    query_vec = embed_model.encode([query])
    D, I = st.session_state.memory_index.search(query_vec, min(top_k, len(st.session_state.memory_texts)))
    return [st.session_state.memory_texts[i] for i in I[0]]

# ==============================
# RETRIEVAL + RERANK
# ==============================

def retrieve_and_rerank(query):
    query_vec = embed_model.encode([query])

    D, I = index.search(np.array(query_vec), TOP_K)
    retrieved_docs = [documents[i] for i in I[0]]

    pairs = [[query, doc] for doc in retrieved_docs]
    scores = cross_encoder.predict(pairs)

    ranked = sorted(zip(retrieved_docs, scores),
                    key=lambda x: x[1],
                    reverse=True)

    return [doc for doc, score in ranked[:RERANK_TOP_K]]

# ==============================
# SUMMARIZATION (FIXED)
# ==============================

def summarize_text(text):
    if len(text) < 500:
        return text

    out = summarizer(
        text,
        max_new_tokens=120,
        do_sample=False
    )
    return out[0]["generated_text"]

# ==============================
# SIMPLE GENERATOR (LLM MOCK)
# ==============================

def generate_answer(context, query):
    return f"""
Context Used:
{context}

Answer:
Based on the retrieved and re-ranked context, the answer to your question 
'{query}' is derived from the most relevant knowledge chunks.
"""

# ==============================
# STREAMLIT UI
# ==============================

st.title("🔥 Mini RAG Chatbot with Re-Ranking + Memory")

query = st.text_input("Ask your academic question:")

if st.button("Get Answer") and query:

    reranked_docs = retrieve_and_rerank(query)
    memory_context = retrieve_memory(query)

    full_context = "\n".join(reranked_docs + memory_context)
    compressed_context = summarize_text(full_context)

    answer = generate_answer(compressed_context, query)
    update_memory(query)

    st.subheader("📌 Answer")
    st.write(answer)

    st.subheader("🔍 Retrieved Context")
    st.write(reranked_docs)

    if memory_context:
        st.subheader("🧠 Memory Context")
        st.write(memory_context)