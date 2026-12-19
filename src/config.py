from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_DIR = ROOT / "chroma_db"
COLLECTION = "tourisme_tunisie"

EMBED_MODEL = "intfloat/multilingual-e5-small"  # multilingue, 512 tokens
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K = 4

# Pour chaque extrait : titre, URL d'origine et pages d'origine (dans l'ordre).
# Sert a citer la page du document ORIGINAL dans les sources.
DOCS = {
    "01_ONTT_Culture_extrait.pdf": {
        "title": "Catalogue ONTT - Culture",
        "url": "https://brochures.discovertunisia.com/Catalogue_ontt_Culture/img/catalogue-Culture.pdf",
        "pages": [18, 20, 24, 26, 28, 30, 32, 34, 36, 38, 40],
    },
    "02_ONTT_Nature_extrait.pdf": {
        "title": "Catalogue ONTT - Nature",
        "url": "https://brochures.discovertunisia.com/Catalogue_ontt_Nature/img/catalogue-Nature.pdf",
        "pages": [8, 10, 18, 20, 21, 24, 28, 30, 32, 33],
    },
    "03_ONTT_Balneaire_extrait.pdf": {
        "title": "Catalogue ONTT - Balneaire",
        "url": "https://brochures.discovertunisia.com/Catalogue_ontt_balneaire/img/catalogue_Balneaire.pdf",
        "pages": [3, 17, 20, 24, 28, 32, 36, 40, 41],
    },
    "04_OTEDD_Tourisme_durable_extrait.pdf": {
        "title": "Guide pour un tourisme durable en Tunisie (OTEDD, 2010)",
        "url": "https://www.environnement.gov.tn/fileadmin/Bibliotheque/Developpement_durable/Guide_pour_un_tourisme_durable_.pdf",
        "pages": list(range(4, 13)),
    },
}

# --- Retrieval / generation ---
# Seuil de similarite cosinus : en dessous, le corpus est juge insuffisant et le LLM
# n'est pas appele. A CALIBRER avec le mode diagnostic (voir README).
MIN_SCORE = 0.75
GROQ_MODEL_DEFAULT = "openai/gpt-oss-20b"  # surchargeable via GROQ_MODEL dans .env
MAX_TOKENS = 1024
TEMPERATURE = 0.2
NO_INFO_MESSAGE = (
    "Je ne peux pas répondre : le corpus documentaire ne contient pas "
    "d'information suffisante sur cette question."
)
