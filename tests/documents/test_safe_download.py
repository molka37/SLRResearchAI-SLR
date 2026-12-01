"""Téléchargement des PDF : adresses internes refusées (SSRF), taille plafonnée. Aucun accès réseau :
transport httpx simulé et résolveur DNS injecté."""

import httpx
import pytest

from slrresearch.documents import pdf_loader
from slrresearch.documents.safe_download import (
    DownloadTooLargeError, UnsafeURLError, bounded_get, check_public_url, safe_client,
)
from slrresearch.pipeline.stages import documents

PUBLIC = "93.184.216.34"


def resolver(table):
    def resolve(host):
        if host not in table:
            raise OSError("inconnu")
        return table[host]
    return resolve


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8501/", "http://localhost/admin", "http://[::1]/", "http://169.254.169.254/latest/meta-data",
    "http://10.0.0.5/x.pdf", "http://192.168.1.1/", "http://0.0.0.0/", "http://[::ffff:127.0.0.1]/",
    "file:///etc/passwd", "ftp://example.org/a.pdf", "http://user:pass@example.org/a.pdf", "http://printer.local/",
])
def test_urls_internes_ou_schemas_exotiques_refuses(url):
    with pytest.raises(UnsafeURLError):
        check_public_url(url, resolver({"example.org": [PUBLIC]}))


def test_nom_d_hote_resolu_vers_une_adresse_privee_refuse():
    with pytest.raises(UnsafeURLError):
        check_public_url("https://evil.example/a.pdf", resolver({"evil.example": [PUBLIC, "10.1.2.3"]}))
    with pytest.raises(UnsafeURLError):
        check_public_url("https://nowhere.example/a.pdf", resolver({}))
    check_public_url("https://arxiv.example/a.pdf", resolver({"arxiv.example": [PUBLIC]}))


def test_redirection_vers_une_adresse_interne_bloquee():
    def handler(request):
        if request.url.host == PUBLIC:
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:8501/secret"})
        return httpx.Response(200, content=b"%PDF-secret")

    with safe_client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(UnsafeURLError):
            bounded_get(client, f"http://{PUBLIC}/paper.pdf")


def test_reponse_trop_grande_interrompue():
    big = httpx.MockTransport(lambda r: httpx.Response(200, content=b"%PDF" + b"0" * 5000))
    with safe_client(transport=big) as client:
        with pytest.raises(DownloadTooLargeError):
            bounded_get(client, f"http://{PUBLIC}/a.pdf", max_bytes=1000)
        _, body = bounded_get(client, f"http://{PUBLIC}/a.pdf", max_bytes=10_000)
    assert body.startswith(b"%PDF")


def test_meta_citation_pdf_url_interne_non_suivie():
    page = b'<html><meta name="citation_pdf_url" content="http://192.168.0.10/internal.pdf"></html>'
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=page))
    with safe_client(transport=transport) as client:
        with pytest.raises(UnsafeURLError):
            documents._try_pdf(client, f"http://{PUBLIC}/landing")


def test_pdf_au_dela_du_plafond_de_pages_refuse(monkeypatch):
    class Reader:
        def __init__(self, source):
            self.pages = [object()] * (pdf_loader.MAX_PDF_PAGES + 1)

    monkeypatch.setattr(pdf_loader, "PdfReader", Reader)
    with pytest.raises(ValueError, match="trop long"):
        pdf_loader.extract_pdf_pages(b"")
