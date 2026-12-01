"""Téléchargement sûr de documents à partir d'URL non fiables.

Les URL de PDF viennent des métadonnées OpenAlex / Crossref / Semantic Scholar et des pages HTML des éditeurs
(<meta citation_pdf_url>) : n'importe qui peut y écrire. Sans garde, l'application irait chercher
`http://127.0.0.1:8501/…`, `http://169.254.169.254/…` (métadonnées cloud) ou une machine du réseau local
(SSRF), ou chargerait en mémoire un fichier de plusieurs gigaoctets. Règles :

- schéma `http` ou `https` uniquement, pas d'identifiants dans l'URL ;
- l'hôte doit se résoudre UNIQUEMENT vers des adresses publiques (ni boucle locale, ni privée, ni lien local,
  ni réservée) ; contrôlé avant CHAQUE requête, redirections comprises (crochet `request` d'httpx) ;
- taille lue en flux et plafonnée (`MAX_DOWNLOAD_BYTES`), annonce `Content-Length` vérifiée d'abord.

Limite connue : entre la résolution DNS et la connexion, un serveur DNS hostile pourrait changer de réponse
(DNS rebinding). Le risque résiduel est faible pour un outil local, qui ne renvoie jamais la réponse brute.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Callable

import httpx

MAX_DOWNLOAD_BYTES = 40 * 1024 * 1024
ALLOWED_SCHEMES = {"http", "https"}

Resolver = Callable[[str], "list[str]"]


class UnsafeURLError(ValueError):
    """URL refusée avant toute connexion (schéma, identifiants, adresse non publique)."""


class DownloadTooLargeError(ValueError):
    """Réponse plus grande que le plafond autorisé."""


def system_resolver(host: str) -> list[str]:
    return [info[4][0] for info in socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)]


def check_public_url(url: str | httpx.URL, resolve: Resolver = system_resolver) -> None:
    """Lève `UnsafeURLError` si `url` ne vise pas exclusivement des adresses publiques en http(s)."""
    parsed = httpx.URL(str(url))
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise UnsafeURLError(f"schéma refusé : {parsed.scheme or '(aucun)'}")
    if parsed.userinfo:
        raise UnsafeURLError("identifiants dans l'URL refusés")
    host = parsed.host
    if not host:
        raise UnsafeURLError("URL sans hôte")
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        if host.lower() == "localhost" or host.lower().endswith((".localhost", ".local", ".internal")):
            raise UnsafeURLError(f"hôte local refusé : {host}") from None
        try:
            addresses = [ipaddress.ip_address(a.split("%")[0]) for a in resolve(host)]
        except OSError as exc:
            raise UnsafeURLError(f"hôte introuvable : {host}") from exc
    if not addresses:
        raise UnsafeURLError(f"hôte sans adresse : {host}")
    for address in addresses:
        mapped = getattr(address, "ipv4_mapped", None) or address
        if not mapped.is_global or mapped.is_multicast:
            raise UnsafeURLError(f"adresse non publique refusée : {host} → {address}")


def safe_client(
    *, timeout: float = 30, headers: dict | None = None, resolve: Resolver = system_resolver,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    """Client httpx qui contrôle l'URL de chaque requête, redirections comprises."""
    def guard(request: httpx.Request) -> None:
        check_public_url(request.url, resolve)

    return httpx.Client(
        follow_redirects=True, max_redirects=5, timeout=timeout, headers=headers,
        event_hooks={"request": [guard]}, transport=transport,
    )


def bounded_get(client: httpx.Client, url: str, max_bytes: int = MAX_DOWNLOAD_BYTES) -> tuple[httpx.Response, bytes]:
    """GET lu en flux et interrompu au-delà de `max_bytes` (jamais tout le corps en mémoire avant contrôle)."""
    with client.stream("GET", url) as response:
        response.raise_for_status()
        declared = response.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > max_bytes:
            raise DownloadTooLargeError(f"{declared} octets annoncés (plafond {max_bytes})")
        body = bytearray()
        for chunk in response.iter_bytes():
            body.extend(chunk)
            if len(body) > max_bytes:
                raise DownloadTooLargeError(f"plus de {max_bytes} octets reçus")
    return response, bytes(body)
