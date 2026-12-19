"""Affiche les resultats intermediaires du pipeline (pour la fiche-reponse).
Usage : python -m src.diagnostics
"""
import chromadb
from sentence_transformers import SentenceTransformer

from src.config import COLLECTION, DB_DIR, DOCS, EMBED_MODEL
from src.ingest import chunk_pages, load_pages


def main():
    pages = load_pages()

    print("=== 1. DOCUMENTS CHARGES ===")
    for fname, info in DOCS.items():
        pg = [p for p in pages if p["file"] == fname]
        chars = sum(len(p["text"]) for p in pg)
        print(f"- {fname} | {info['title']} | {len(pg)} pages avec texte | {chars} caracteres")
        print(f"  URL : {info['url']}")

    print("\n=== 2. TEXTE APRES EXTRACTION / PRETRAITEMENT (page 1 du 1er document) ===")
    print(f"[{pages[0]['source']}, p. {pages[0]['page']}]")
    print(pages[0]["text"][:700])

    chunks = chunk_pages(pages)
    print(f"\n=== 3. CHUNKING : {len(chunks)} chunks ===")
    for c in (chunks[0], chunks[len(chunks) // 2]):
        print("\nMETADONNEES :", c["metadata"])
        print("CONTENU     :", c["text"][:400])

    print("\n=== 4. EMBEDDINGS ET INDEXATION ===")
    model = SentenceTransformer(EMBED_MODEL)
    col = chromadb.PersistentClient(path=str(DB_DIR)).get_collection(COLLECTION)
    print("Modele d'embedding   :", EMBED_MODEL)
    print("Dimension des vecteurs:", model.get_sentence_embedding_dimension())
    print("Vecteurs indexes     :", col.count())
    print("Metrique de l'index  :", col.metadata)


if __name__ == "__main__":
    main()
