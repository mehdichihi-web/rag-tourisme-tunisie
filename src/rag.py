"""Etapes 6 a 8 : Retrieval -> Context Augmentation -> Answer Generation."""
import os
import re
from functools import lru_cache

from dotenv import load_dotenv

from src.config import (COLLECTION, DB_DIR, EMBED_MODEL, GROQ_MODEL_DEFAULT,
                        MAX_TOKENS, MIN_SCORE, NO_INFO_MESSAGE, TEMPERATURE, TOP_K)

load_dotenv()

SYSTEM_PROMPT = f"""Tu es un assistant documentaire sur le tourisme en Tunisie.
Règles strictes :
1. Réponds UNIQUEMENT à partir des extraits numérotés fournis dans le contexte.
2. N'utilise aucune connaissance extérieure et n'invente aucun fait.
3. Cite les extraits utilisés avec leur numéro entre crochets, par exemple [1] ou [2][3].
4. Si les extraits ne permettent pas de répondre, réponds exactement :
   "{NO_INFO_MESSAGE}"
5. Réponds en français, de façon claire et concise."""


@lru_cache(maxsize=1)
def _resources():
    import chromadb
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    col = chromadb.PersistentClient(path=str(DB_DIR)).get_collection(COLLECTION)
    return model, col


def retrieve(question: str, k: int = TOP_K):
    """6. Retrieval : vectorise la question et renvoie les Top-k chunks avec leur score."""
    model, col = _resources()
    emb = model.encode(["query: " + question], normalize_embeddings=True)
    res = col.query(query_embeddings=emb.tolist(), n_results=k)
    return [{"text": d, "metadata": m, "score": round(1 - dist, 4)}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0],
                                  res["distances"][0])]


def build_prompt(question: str, chunks) -> str:
    """7. Context Augmentation : question + extraits numerotes avec leur source."""
    blocks = []
    for i, c in enumerate(chunks, 1):
        m = c["metadata"]
        blocks.append(f"[{i}] ({m['source']}, p. {m['page']})\n{c['text']}")
    return ("CONTEXTE :\n\n" + "\n\n".join(blocks) +
            f"\n\nQUESTION : {question}\n\nRÉPONSE :")


def generate(prompt: str) -> str:
    """8. Answer Generation avec l'API Groq."""
    from groq import Groq
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY manquante : creez un fichier .env (voir .env.example).")
    client = Groq(api_key=key)
    resp = client.chat.completions.create(
        model=os.getenv("GROQ_MODEL", GROQ_MODEL_DEFAULT),
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": prompt}],
        temperature=TEMPERATURE, max_completion_tokens=MAX_TOKENS)
    return (resp.choices[0].message.content or "").strip()


def cited_sources(answer: str, chunks):
    """Sources effectivement citees ([n] dans la reponse) ; sinon tous les chunks."""
    nums = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    used = [c for i, c in enumerate(chunks, 1) if i in nums] or chunks
    seen, out = set(), []
    for c in used:
        m = c["metadata"]
        key = (m["source"], m["page"])
        if key not in seen:
            seen.add(key)
            out.append({"source": m["source"], "page": m["page"], "url": m["url"]})
    return out


def answer_question(question: str, k: int = TOP_K, min_score: float = MIN_SCORE):
    chunks = retrieve(question, k)
    best = chunks[0]["score"] if chunks else 0.0
    if best < min_score:  # corpus insuffisant : on n'appelle pas le LLM
        return {"answer": NO_INFO_MESSAGE, "sources": [], "chunks": chunks,
                "sufficient": False}
    answer = generate(build_prompt(question, chunks))
    refused = NO_INFO_MESSAGE[:40] in answer
    return {"answer": answer, "sources": [] if refused else cited_sources(answer, chunks),
            "chunks": chunks, "sufficient": not refused}
