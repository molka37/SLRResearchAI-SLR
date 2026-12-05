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

    model = ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key, temperature=0)
    if "gpt-oss" in settings.groq_model:
        # Les tokens de raisonnement comptent dans le quota tokens/minute de Groq : raisonnement court et sortie
        # bornée (nos réponses sont de petits JSON) pour éviter les 429 en chaîne.
        model.reasoning_effort = "low"
        model.max_tokens = DEFAULT_MAX_TOKENS
    return model


DEFAULT_MAX_TOKENS = 2048
PLANNING_MAX_TOKENS = 8192


def tune_for_planning(model, model_name: str):
    """La décomposition des RQ renvoie un long JSON. Les modèles à raisonnement gpt-oss peuvent épuiser le
    budget de sortie par défaut avant de l'écrire : budget élargi et raisonnement court."""
    if "gpt-oss" in model_name:
        model.max_tokens = PLANNING_MAX_TOKENS
        model.reasoning_effort = "low"
        # Mode JSON de Groq : sans lui, le modèle a produit un JSON mal formé (accolade oubliée).
        model.model_kwargs = {**(getattr(model, "model_kwargs", None) or {}), "response_format": {"type": "json_object"}}
    return model


def build_embeddings(settings: Settings | None = None) -> HashingEmbeddings:
    """Embeddings en mémoire (voir core/embeddings.py) : pas de service local à démarrer."""
    return build_local_embeddings()
