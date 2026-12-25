import os
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("DB_NAME", "regintel")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "filings_chunks")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

st.set_page_config(page_title="RegIntel | MongoDB RAG", layout="wide")
st.title("RegIntel: Regulatory & Earnings Intelligence Engine")
st.caption("Semantic search & cited Q&A over filings and transcripts stored in MongoDB.")

@st.cache_resource
def get_collection():
    client = MongoClient(MONGODB_URI)
    return client[DB_NAME][COLLECTION_NAME]

@st.cache_resource
def get_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom != 0 else 0.0

def search_filings(collection, query_vector: list[float], filters: dict, limit: int = 5):
    vs_stage = {
        "index": "vector_index",
        "path": "embedding",
        "queryVector": query_vector,
        "numCandidates": 60,
        "limit": limit,
    }
    if filters:
        vs_stage["filter"] = filters

    pipeline = [
        {"$vectorSearch": vs_stage},
        {
            "$project": {
                "_id": 0,
                "ticker": 1,
                "sector": 1,
                "doc_type": 1,
                "period": 1,
                "source_file": 1,
                "chunk_index": 1,
                "text": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    return list(collection.aggregate(pipeline))

def synthesize_answer(query: str, chunks: list[dict]) -> str:
    if not GEMINI_API_KEY:
        return "*(No `GEMINI_API_KEY` set — showing the top-ranked source excerpts below.)*"

    from google import genai
    context = "\n\n".join(
        f"[{c['ticker']} | {c['period']} | {c['source_file']} | chunk {c['chunk_index']}]\n{c['text']}"
        for c in chunks
    )
    client = genai.Client(api_key=GEMINI_API_KEY)
    resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=(
            "You are a disciplined Indian securities market research analyst. "
            "Answer ONLY using the provided filing excerpts. "
            "Cite every claim inline as [TICKER | PERIOD | FILE]. "
            "If the excerpts do not contain the answer, state that clearly.\n\n"
            f"Question: {query}\n\nExcerpts:\n{context}"
        ),
    )
    return resp.text

if not MONGODB_URI:
    st.error("Missing `MONGODB_URI` in `.env`.")
    st.stop()

collection = get_collection()
model = get_model()

# Sidebar filters
st.sidebar.header("Metadata Filters")
doc_types = ["All"] + sorted(collection.distinct("doc_type"))
files = ["All"] + sorted(collection.distinct("source_file"))

selected_doc_type = st.sidebar.selectbox("Document Type", doc_types)
selected_file = st.sidebar.selectbox("Source File", files)
top_k = st.sidebar.slider("Top-K Chunks", min_value=3, max_value=10, value=5)

filters = {}
if selected_doc_type != "All":
    filters["doc_type"] = selected_doc_type
if selected_file != "All":
    filters["source_file"] = selected_file

query = st.text_input(
    "Ask a research or compliance question:",
    placeholder="e.g., What did Tata Motors management say about EV demand or margins?",
)

if st.button("Run Intelligence Search", type="primary") and query.strip():
    with st.spinner("Searching MongoDB embeddings..."):
        query_vec = model.encode(query).tolist()
        results = search_filings(collection, query_vec, filters, limit=top_k)

    if not results:
        st.warning("No matching chunks found for the current query and filters.")
    else:
        st.subheader("Synthesized Answer")
        st.markdown(synthesize_answer(query, results))

        st.subheader("Source Citations & Similarity Scores")
        for r in results:
            label = f"{r['source_file']} | chunk {r['chunk_index']} (score: {r['score']:.4f})"
            with st.expander(label):
                st.write(r["text"])