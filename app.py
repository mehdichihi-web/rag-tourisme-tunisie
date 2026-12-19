import streamlit as st

from src.config import MIN_SCORE, TOP_K
from src.rag import answer_question

st.set_page_config(page_title="Assistant Tourisme Tunisie", page_icon="🇹🇳")
st.title("🇹🇳 Assistant documentaire : tourisme en Tunisie")
st.caption(
    "Réponses fondées uniquement sur le corpus (catalogues ONTT et guide OTEDD)."
)

with st.sidebar:
    st.header("Paramètres")
    k = st.slider("Nombre de chunks (Top-k)", 1, 8, TOP_K)
    min_score = st.slider("Seuil de similarité", 0.0, 1.0, MIN_SCORE, 0.01)
    diag = st.toggle("Mode diagnostic (afficher les chunks)", value=False)
    if st.button("Effacer l'historique"):
        st.session_state.history = []
        st.rerun()

if "history" not in st.session_state:
    st.session_state.history = []


def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for s in sources:
                st.markdown(f"- {s['source']}, p. {s['page']} ([lien]({s['url']}))")


def show_chunks(chunks):
    with st.expander("Mode diagnostic : chunks récupérés"):
        for i, c in enumerate(chunks, 1):
            m = c["metadata"]
            st.markdown(
                f"**[{i}] score = {c['score']}** · {m['source']}, p. {m['page']}"
            )
            st.text(c["text"])


for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        show_sources(turn["sources"])
        if turn["diag"]:
            show_chunks(turn["chunks"])

if question := st.chat_input("Posez votre question sur le tourisme en Tunisie..."):
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Recherche dans le corpus..."):
            try:
                r = answer_question(question, k=k, min_score=min_score)
            except Exception as e:
                st.error(f"Erreur : {e}")
                st.stop()
        st.write(r["answer"])
        show_sources(r["sources"])
        if diag:
            show_chunks(r["chunks"])
    st.session_state.history.append(
        {
            "question": question,
            "answer": r["answer"],
            "sources": r["sources"],
            "chunks": r["chunks"],
            "diag": diag,
        }
    )
