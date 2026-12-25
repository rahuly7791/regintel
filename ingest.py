import os
from pathlib import Path
from dotenv import load_dotenv
try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF2 import PdfReader
from pymongo import MongoClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("DB_NAME", "regintel")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "filings_chunks")
DATA_DIR = Path("data")

def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    return "\n\n".join(pages)

def infer_metadata(filename: str) -> dict:
    return {
        "ticker": filename.split("_")[0].upper().replace(".PDF", ""),
        "sector": "General",
        "doc_type": "sebi_circular" if "sebi" in filename.lower() else "earnings_transcript",
        "period": "FY27",
    }

def main():
    if not MONGODB_URI:
        raise ValueError("Set MONGODB_URI in your .env file first.")

    client = MongoClient(MONGODB_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " "],
    )

    pdf_files = list(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {DATA_DIR.resolve()}. Add PDFs and re-run.")
        return

    for pdf_path in pdf_files:
        print(f"Processing {pdf_path.name}...")
        raw_text = extract_text_from_pdf(pdf_path)
        if not raw_text:
            print(f"  Skipped (no extractable text): {pdf_path.name}")
            continue

        chunks = splitter.split_text(raw_text)
        meta = infer_metadata(pdf_path.name)
        embeddings = model.encode(chunks, show_progress_bar=False)

        docs = []
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            docs.append({
                "source_file": pdf_path.name,
                "chunk_index": i,
                "ticker": meta["ticker"],
                "sector": meta["sector"],
                "doc_type": meta["doc_type"],
                "period": meta["period"],
                "text": chunk,
                "embedding": emb.tolist(),
            })

        collection.delete_many({"source_file": pdf_path.name})
        collection.insert_many(docs)
        print(f"  Inserted {len(docs)} chunks for {pdf_path.name}")

    print("Done! Open MongoDB Compass and refresh to see regintel -> filings_chunks.")

if __name__ == "__main__":
    main()