# RegIntel — AI-Powered Regulatory & Earnings Intelligence Engine

RegIntel is a cloud-deployed Retrieval-Augmented Generation (RAG) platform built for researching Indian securities market filings, SEBI circulars, and corporate earnings transcripts.

## Key Features
- **Hybrid Search (RRF):** Combines MongoDB Atlas `$vectorSearch` (semantic) and `$search` (keyword/BM25) using Reciprocal Rank Fusion for accurate retrieval of both concepts and exact financial terms.
- **Self-Service PDF Ingestion:** Upload PDF filings directly through the Streamlit sidebar with automatic page-by-page text extraction, chunking, embedding, and MongoDB Atlas indexing.
- **Grounded Citations & Page Numbers:** Synthesizes answers with inline `[TICKER | PERIOD | FILE]` citations and expandable source excerpts displaying exact page numbers and RRF scores.
- **Graceful LLM Fallback:** Wraps Gemini API calls with error handling so ranked source excerpts remain accessible even during rate limits.

## Tech Stack
- **Frontend / Cloud Hosting:** Streamlit & Streamlit Community Cloud
- **Database & Retrieval:** MongoDB Atlas (Vector Search + Atlas Search)
- **Embeddings:** SentenceTransformers
- **LLM Synthesis:** Google Gemini (`gemini-3.5-flash-lite`)
- **PDF Parsing:** `pypdf`
