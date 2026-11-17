"""Préparation du texte avant le RAG : bibliographie et en-têtes de page retirés."""

from slrresearch.documents.text_cleaning import (
    find_running_headers, looks_like_reference_list, prepare_pages_for_evidence, strip_references, strip_running_headers,
)

BODY = "Sensitivity reached 0.97 and specificity was 0.41 across the three review datasets we analysed in this study."
REFS = (
    "References 1. Gurevitch, J., Koricheva, J., Nakagawa, S. & Stewart, G. Meta-analysis and the science of research "
    "synthesis. Nature 555, 175–182 (2018). 2. Moher, D. & Tsertsvadze, A. Systematic reviews: when is an update an "
    "update? The Lancet 367, 881–883 (2006). 3. Matsui, K. et al. Human-Comparable Sensitivity of Large Language Models "
    "in Identifying Eligible Studies. Journal of Medical Internet Research 26, e52758 (2024). 4. Cohen AM, Hersh WR, "
    "Peterson K, Yen PY. Reducing workload in systematic review preparation. J Am Med Inform Assoc. 2006;13(2):206–19."
)


def test_bibliographie_coupee_au_titre_et_texte_precedent_conserve():
    pages = ["Intro text about screening.", "Methods text.", "Results text.", f"{BODY} {REFS}"]
    cleaned = strip_references(pages)
    assert cleaned[3] == BODY and "Matsui" not in cleaned[3]
    assert cleaned[:3] == pages[:3]


def test_annexe_apres_la_bibliographie_conservee():
    legend = "Legends Figure 1: Precision and recall of six LLMs across six prompts with different bias towards inclusion."
    pages = ["a", "b", "c", f"{BODY} {REFS}", f"{REFS[14:]}\n\n{legend}"]
    cleaned = strip_references(pages)
    assert cleaned[4] == legend


def test_titre_references_ignore_en_debut_de_document():
    pages = ["References 1. Smith J. see below.", "b", "c", "d", "e"]
    assert strip_references(pages) == pages


def test_resultat_avec_citation_n_est_pas_une_bibliographie():
    text = BODY + " These figures are close to those of Smith et al. (2023) and Li et al. (2024) on similar data."
    assert not looks_like_reference_list(text)
    assert looks_like_reference_list(REFS)


def test_en_tetes_repetes_retires_meme_colles_au_texte():
    header = "Page {n} of 14 Dennstädt et al. Systematic Reviews (2024) 13:158"
    bodies = [f"{word} {BODY}" for word in ("First,", "Second,", "Third,", "Fourth,")]
    pages = [f"{header.format(n=n)}\n\n{body}" for n, body in enumerate(bodies, 1)]
    pages.append(header.format(n=5) + "results of the second model were similar.")
    assert find_running_headers(pages) == ["Page # of # Dennstädt et al. Systematic Reviews (#) #:#"]
    cleaned = strip_running_headers(pages)
    assert all("Dennstädt" not in page for page in cleaned)
    assert cleaned[0] == bodies[0] and cleaned[4] == "results of the second model were similar."


def test_numero_de_page_seul_ne_supprime_pas_les_chiffres():
    bodies = [f"{word} {BODY}" for word in ("First,", "Second,", "Third,", "Fourth,")]
    pages = [f"{n}\n\n{body}" for n, body in enumerate(bodies, 1)]
    assert prepare_pages_for_evidence(pages) == bodies  # « 0.97 » et « 0.41 » intacts


def test_en_tetes_de_plateforme_fusionnes_au_texte_retires():
    page = ("Confidential: For Review Only 2 Author Name et al. Machine learning has been studied. Wallace et al. "
            "implement Page 2 of 14 https://mc.manuscriptcentral.com/jamia Journal of the American Medical Informatics "
            "Association a new tool. https://doi.org/10.1101/2023.12.17.23300102doi: medRxiv preprint")
    cleaned = strip_running_headers([page])[0]
    assert cleaned == "Machine learning has been studied. Wallace et al. implement a new tool."
