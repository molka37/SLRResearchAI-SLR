import os
from dataclasses import dataclass

from dotenv import load_dotenv

from slrresearch.core.embeddings import HashingEmbeddings, build_local_embeddings


load_dotenv()


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")  # jamais de clé dans le code : .env ou saisie dans l'interface
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


def build_model(settings: Settings):
    """Modèle de chat : Groq uniquement."""
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY manquante : renseignez-la dans .env ou dans l'interface")
    from langchain_groq import ChatGroq

    return ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key, temperature=0)


def build_embeddings(settings: Settings | None = None) -> HashingEmbeddings:
    """Embeddings en mémoire (voir core/embeddings.py) : pas de service local à démarrer."""
    return build_local_embeddings()
