"""Pipeline d'ingestion : Loading -> Parsing -> Chunking -> Embeddings -> Indexing."""
import re
import sys

import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION, DATA_DIR, DB_DIR,
                        DOCS, EMBED_MODEL)


def clean(text: str) -> str:
    """Preprocessing : retire les cesures et normalise les espaces."""
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\n(?=[a-zà-ÿ])", "", text)      # mot coupe en fin de ligne
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pages():
    """1. Loading + 2. Parsing : une entree par page avec texte."""
    pages = []
    for fname, info in DOCS.items():
        doc = fitz.open(DATA_DIR / fname)
        for i, page in enumerate(doc):
            text = clean(page.get_text("text", sort=True))
            if len(text) < 80:  # page de photo / vide
                continue
            pages.append({
                "text": text,
                "source": info["title"],
                "file": fname,
                "url": info["url"],
                "page": info["pages"][i],  # page du document d'origine
            })
    return pages


def chunk_pages(pages):
    """3. Chunking + metadonnees (source, page, url)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "])
    chunks = []
    for p in pages:
        for j, piece in enumerate(splitter.split_text(p["text"])):
            if len(piece) < 100:  # titres / legendes isoles : bruit pour la recherche
                continue
            meta = {k: p[k] for k in ("source", "file", "url", "page")}
            meta["chunk"] = j
            chunks.append({"text": piece, "metadata": meta})
    return chunks


def index_chunks(chunks):
    """4. Embeddings + 5. Indexing dans Chroma."""
    import chromadb
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)
    # e5 : prefixe "passage: " pour les documents, "query: " pour les questions
    embeddings = model.encode(["passage: " + c["text"] for c in chunks],
                              normalize_embeddings=True, show_progress_bar=True)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(ids=[f"c{i}" for i in range(len(chunks))],
            documents=[c["text"] for c in chunks],
            embeddings=embeddings.tolist(),
            metadatas=[c["metadata"] for c in chunks])
    print(f"{len(chunks)} chunks indexes dans {DB_DIR}")


if __name__ == "__main__":
    pages = load_pages()
    chunks = chunk_pages(pages)
    print(f"{len(pages)} pages avec texte -> {len(chunks)} chunks")
    if "--dry-run" in sys.argv:
        for c in chunks[:3]:
            print("\n---", c["metadata"]); print(c["text"][:300])
    else:
        index_chunks(chunks)
