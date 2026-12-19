"""Execute les 5 tests de la fiche-reponse et affiche les resultats a copier.
Usage : python -m src.evaluate
Verifiez chaque 'attendu' dans les PDF du dossier data/ avant de remplir la fiche.
"""
from src.rag import answer_question

TESTS = [
    ("T1 explicite", "Qui a fondé Carthage selon le récit légendaire, et en quelle année ?"),
    ("T2 explicite", "Combien de parcs nationaux compte la Tunisie ?"),
    ("T3 multi-passages", "Quels sont les principaux risques de non-durabilité du tourisme tunisien ?"),
    ("T4 reformulation", "Quel est le nombre d'espaces naturels protégés de type parc national dans le pays ?"),
    ("T5 absente", "Quels sont les meilleurs restaurants de Rome ?"),
]

for name, question in TESTS:
    r = answer_question(question)
    print("=" * 78)
    print(f"{name} | QUESTION : {question}")
    print("--- Top-k chunks recuperes ---")
    for i, c in enumerate(r["chunks"], 1):
        m = c["metadata"]
        print(f"[{i}] score={c['score']} | {m['source']}, p. {m['page']}")
    print("--- Reponse generee ---")
    print(r["answer"])
    print("--- Sources affichees ---")
    print(r["sources"] or "aucune")
    print("Corpus suffisant ?", r["sufficient"])
