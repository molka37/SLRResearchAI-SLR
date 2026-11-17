"""Configuration des véritables outils de recherche scientifique."""

import os
import time

import httpx

from slrresearch.search.tools import SearchTool, ToolRegistry, crossref_search, openalex_search, rebuild_openalex_abstract


SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"


def semantic_scholar_search(query: str, limit: int) -> list[dict]:
    """Appelle la véritable API Semantic Scholar puis normalise sa réponse."""
    headers = {"x-api-key": os.environ["SEMANTIC_SCHOLAR_API_KEY"]} if os.environ.get("SEMANTIC_SCHOLAR_API_KEY") else {}
    for delay in (3, 8, 20, None):  # API publique : 429 fréquents, on réessaie avec des pauses croissantes
        response = httpx.get(
            SEMANTIC_SCHOLAR_URL,
            params={
                "query": query,
                "limit": limit,
                "fields": "title,abstract,externalIds,url,openAccessPdf,year",
            },
            timeout=20,
            **({"headers": headers} if headers else {}),
        )
        if getattr(response, "status_code", 200) != 429 or delay is None:
            break
        time.sleep(delay)
    response.raise_for_status()
    return [
        {
            "id": item.get("paperId", ""),
            "title": item.get("title") or "Sans titre",
            "abstract": item.get("abstract") or "",
            "doi": (item.get("externalIds") or {}).get("DOI", ""),
            "url": (
                (item.get("openAccessPdf") or {}).get("url")
                or item.get("url", "")
            ),
            "open_access": bool((item.get("openAccessPdf") or {}).get("url")),
            "year": item.get("year"),
        }
        for item in response.json().get("data", [])
    ]


def openalex_strict_search(query: str, limit: int) -> list[dict]:
    """OpenAlex restreint au titre + résumé.

    Le paramètre `search` est flou et porte sur le texte intégral : « LLM … speed » remonte des
    articles sur OpenAlex lui-même ou sur la « vitesse de recherche » des oiseaux. Le filtre
    `title_and_abstract.search` respecte les guillemets et AND/OR. En cas d'erreur 4xx
    (syntaxe refusée), on retombe sur la recherche standard du TD03.
    """
    try:
        response = httpx.get(
            "https://api.openalex.org/works",
            params={"filter": f"title_and_abstract.search:{query.replace(',', ' ')}", "per-page": limit},
            timeout=20,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429 or exc.response.status_code >= 500:
            raise
        return openalex_search(query, limit)
    return [
        {
            "id": item["id"].rsplit("/", 1)[-1],
            "title": item.get("title") or "Sans titre",
            "abstract": rebuild_openalex_abstract(item.get("abstract_inverted_index")),
            "doi": item.get("doi") or "",
            "url": (
                (item.get("best_oa_location") or {}).get("pdf_url")
                or (item.get("primary_location") or {}).get("landing_page_url")
                or item["id"]
            ),
            "open_access": bool((item.get("open_access") or {}).get("is_oa")),
            "year": item.get("publication_year"),
        }
        for item in response.json().get("results", [])
    ]


def build_real_registry() -> ToolRegistry:
    """Enregistre uniquement les trois outils externes explicitement autorisés."""
    return ToolRegistry(
        [
            SearchTool("openalex", openalex_strict_search),
            SearchTool("crossref", crossref_search),
            SearchTool("semantic_scholar", semantic_scholar_search),
        ]
    )
