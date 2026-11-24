import csv
import io
from types import SimpleNamespace

from slrresearch.rag.rag_artifacts import ScreeningRecord
from slrresearch.reporting.references import (
    bibtex_key,
    diagnose_references,
    normalize_doi,
    to_bibtex,
    to_csv,
    to_ris,
    write_reference_exports,
)
from slrresearch.screening.artifacts import PaperRecord


def paper(pid, title, **kw):
    return PaperRecord(id=pid, title=title, source=kw.pop("source", "openalex"), **kw)


PAPERS = [
    paper("W1", "LLMs for screening & review_x", abstract="Résumé {avec} accolades", doi="https://doi.org/10.1/ABC", year=2024, url="https://x.org/1"),
    paper("W2", "LLMs for screening again", doi="10.1/def", year=2024, source="crossref"),
    paper("W3", "Étude sans année ni DOI"),
]


def test_normalize_doi_retire_prefixe_et_casse():
    assert normalize_doi("https://doi.org/10.1/ABC") == "10.1/abc"
    assert normalize_doi("http://dx.doi.org/10.1/ABC") == "10.1/abc"
    assert normalize_doi(None) == "" and normalize_doi("") == ""


def test_cles_bibtex_uniques_meme_pour_titres_proches():
    used: set[str] = set()
    keys = [bibtex_key(p, used) for p in PAPERS[:2]]
    assert keys[0] != keys[1] and len(set(keys)) == 2
    assert keys[0].startswith("llms2024")
    assert bibtex_key(PAPERS[2], set()) == "etude" + "nd"  # accents retirés, pas d'année -> "nd"


def test_bibtex_echappe_les_caracteres_speciaux_et_garde_le_doi_normalise():
    bib = to_bibtex(PAPERS, {"W1": "include"})
    assert "screening \\& review\\_x" in bib
    assert "doi = {10.1/abc}" in bib
    assert "(avec)" in bib and "{avec}" not in bib  # accolades neutralisées : pas de BibTeX cassé
    assert "screening: include" in bib
    assert bib.count("@misc{") == 3
    assert "year" not in bib.split("@misc{")[3]  # pas d'année inventée


def test_ris_structure_et_fins_de_ligne():
    ris = to_ris(PAPERS)
    records = [r for r in ris.split("\r\n\r\n") if r.strip()]
    assert len(records) == 3
    assert all(r.startswith("TY  - GEN") and r.rstrip().endswith("ER  -") for r in records)
    assert "DO  - 10.1/abc" in ris and "PY  - 2024" in ris
    assert "DO  -" not in records[2]


def test_csv_relisible_avec_decisions():
    text = to_csv(PAPERS, {"W1": ("include", "automatic", "règles + LLM")})
    rows = list(csv.DictReader(io.StringIO(text)))
    assert [r["id"] for r in rows] == ["W1", "W2", "W3"]
    assert rows[0]["screening_decision"] == "include" and rows[0]["decided_by"] == "automatic"
    assert rows[1]["screening_decision"] == "" and rows[0]["doi"] == "10.1/abc"


def test_exports_vides_ne_plantent_pas():
    assert to_bibtex([]) == "" and to_ris([]) == ""
    assert to_csv([]).startswith("id,title")


def test_diagnostic_detecte_doublons_de_doi_restants():
    dup = PAPERS + [paper("W4", "Autre", doi="HTTPS://DOI.ORG/10.1/ABC".replace("HTTPS", "https"))]
    diag = diagnose_references(dup)
    assert diag["total"] == 4 and diag["with_doi"] == 3 and diag["without_doi"] == 1
    assert diag["duplicate_dois"] == ["10.1/abc"]
    assert diag["by_source"] == {"crossref": 1, "openalex": 3}
    assert diag["with_abstract"] == 1


def test_write_reference_exports_ecrit_les_six_fichiers_et_filtre_les_retenus(tmp_path):
    records = [
        ScreeningRecord(paper_id="W1", final_decision="include", decided_by="automatic", reason="ok"),
        ScreeningRecord(paper_id="W2", final_decision="exclude", decided_by="human", reason="hors sujet"),
    ]
    info = write_reference_exports(PAPERS, records, tmp_path / "exports")
    names = sorted(p.name for p in (tmp_path / "exports").iterdir())
    assert names == sorted(f"references_{s}.{e}" for s in ("all", "included") for e in ("bib", "ris", "csv"))
    assert info["included"] == 1
    included = (tmp_path / "exports" / "references_included.bib").read_text(encoding="utf-8")
    assert included.count("@misc{") == 1 and "W1" in included and "W2" not in included
    assert (tmp_path / "exports" / "references_all.bib").read_text(encoding="utf-8").count("@misc{") == 3
    assert b"\r\n" in (tmp_path / "exports" / "references_all.ris").read_bytes()
