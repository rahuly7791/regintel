import os
import numpy as np
import streamlit as st
from pypdf import PdfReader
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

def hybrid_search(collection, query_text: str, query_vector: list[float], filters: dict, limit: int = 5):
    k = 60  # Standard RRF smoothing constant
    pool_limit = limit * 4

    # 1. Semantic Vector Search ($vectorSearch)
    vs_stage = {
        "index": "vector_index",
        "path": "embedding",
        "queryVector": query_vector,
        "numCandidates": 60,
        "limit": pool_limit,
    }
    if filters:
        vs_stage["filter"] = filters

    vs_pipeline = [
        {"$vectorSearch": vs_stage},
        {
            "$project": {
                "_id": 1,
                "ticker": 1,
                "sector": 1,
                "doc_type": 1,
                "period": 1,
                "source_file": 1,
                "chunk_index": 1,
                "page_number": 1,
                "text": 1,
                "vs_score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    vs_results = list(collection.aggregate(vs_pipeline))

    # 2. Keyword Search ($search via text_index)
    kw_compound = {
        "must": [{"text": {"query": query_text, "path": "text"}}]
    }
    if filters:
        filter_clauses = [
            {"equals": {"path": field, "value": val}}
            for field, val in filters.items()
        ]
        kw_compound["filter"] = filter_clauses

    kw_pipeline = [
        {"$search": {"index": "text_index", "compound": kw_compound}},
        {"$limit": pool_limit},
        {
            "$project": {
                "_id": 1,
                "ticker": 1,
                "sector": 1,
                "doc_type": 1,
                "period": 1,
                "source_file": 1,
                "chunk_index": 1,
                "page_number": 1,
                "text": 1,
                "kw_score": {"$meta": "searchScore"},
            }
        },
    ]
    try:
        kw_results = list(collection.aggregate(kw_pipeline))
    except Exception:
        kw_results = []

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores = {}
    doc_map = {}

    for rank, doc in enumerate(vs_results, start=1):
        doc_id = str(doc["_id"])
        doc_map[doc_id] = doc
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    for rank, doc in enumerate(kw_results, start=1):
        doc_id = str(doc["_id"])
        if doc_id not in doc_map:
            doc_map[doc_id] = doc
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ranked_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:limit]

    merged = []
    for doc_id in ranked_ids:
        item = doc_map[doc_id]
        item.pop("_id", None)
        item["score"] = round(rrf_scores[doc_id], 4)
        merged.append(item)

    return merged
def ingest_uploaded_pdf(uploaded_file, collection, embedder, ticker: str, doc_type: str, period: str, sector: str = "General"):
    reader = PdfReader(uploaded_file)
    docs_to_insert = []
    chunk_size = 900
    overlap = 150
    chunk_idx = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())
        if len(text) < 40:
            continue

        start = 0
        while start < len(text):
            chunk_text = text[start : start + chunk_size]
            if len(chunk_text.strip()) > 40:
                embedding = embedder.encode(chunk_text).tolist()
                docs_to_insert.append({
                    "ticker": ticker.upper().strip(),
                    "sector": sector.strip(),
                    "doc_type": doc_type,
                    "period": period.strip(),
                    "source_file": uploaded_file.name,
                    "page_number": page_num,
                    "chunk_index": chunk_idx,
                    "text": chunk_text,
                    "embedding": embedding,
                })
                chunk_idx += 1
            start += chunk_size - overlap

    if docs_to_insert:
        collection.insert_many(docs_to_insert)
    return len(docs_to_insert)

def synthesize_answer(query: str, chunks: list[dict]) -> str:
    if not GEMINI_API_KEY:
        return "*(No `GEMINI_API_KEY` set — showing the top-ranked source excerpts below.)*"

    try:
        from google import genai
        context = "\n\n".join(
            f"[{c.get('ticker', 'N/A')} | {c.get('period', 'N/A')} | {c.get('source_file', 'N/A')} | chunk {c.get('chunk_index', 0)}]\n{c['text']}"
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
    except Exception as e:
        return f"*(LLM synthesis temporarily unavailable — showing top-ranked hybrid search excerpts below. Details: `{e}`)*"

if not MONGODB_URI:
    st.error("Missing `MONGODB_URI` in `.env`.")
    st.stop()

collection = get_collection()
model = get_model()

# Sidebar filters
st.sidebar.header("Metadata Filters")
doc_types = ["All"] + sorted(collection.distinct("doc_type"))
files = ["All"] + sorted(collection.distinct("source_file"))
st.markdown("---")
st.subheader("Upload New Filing (PDF)")
uploaded_pdf = st.file_uploader("Choose a PDF", type=["pdf"])
up_ticker = st.text_input("Ticker / Issuer", value="TATAMOTORS")
up_doc_type = st.selectbox("Doc Type", ["Earnings Transcript", "SEBI Circular", "Annual Report", "DRHP / RHP", "Other"])
up_period = st.text_input("Period / Year", value="FY27")
up_sector = st.text_input("Sector", value="Auto")

if st.button("Ingest PDF into MongoDB") and uploaded_pdf is not None:
        with st.spinner("Extracting pages, chunking, and embedding..."):
            count = ingest_uploaded_pdf(
                uploaded_pdf,
                collection,
                embedder,  # Use the same variable name as your SentenceTransformer model
                ticker=up_ticker,
                doc_type=up_doc_type,
                period=up_period,
                sector=up_sector,
            )
        st.success(f"Ingested {count} chunks from {uploaded_pdf.name}!")
        st.rerun()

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
        results = hybrid_search(collection, query, query_vec, filters, limit=top_k)

    if not results:
        st.warning("No matching chunks found for the current query and filters.")
    else:
        st.subheader("Synthesized Answer")
        st.markdown(synthesize_answer(query, results))

        st.subheader("Source Citations & Similarity Scores")
        for r in results:
            page_label = f" | p. {r['page_number']}" if r.get("page_number") else ""
            label = f"{r['source_file']}{page_label} | chunk {r['chunk_index']} (RRF score: {r['score']:.4f})"
            with st.expander(label):
                st.write(r["text"])
