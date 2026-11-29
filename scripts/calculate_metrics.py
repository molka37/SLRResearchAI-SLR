
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slrresearch.rag.diagnostics import rag_behaviour
from slrresearch.reporting.agreement import cohen_kappa, screening_vs_human


def read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def safe_rate(numerator, denominator):
    if not denominator:
        return None
    return round(numerator / denominator, 4)


def calculate_metrics(run_dir: Path) -> dict:
    artifacts = run_dir / "artifacts"

    run = read_json(artifacts / "slr_run.json", {})
    plan = read_json(artifacts / "search_plan.json", {})
    search = read_json(artifacts / "search_results.json", {})
    screening = read_json(artifacts / "screening_details.json", [])
    decisions = read_json(artifacts / "screening_decisions.json", {})
    manifest = read_json(artifacts / "document_manifest.json", {})
    evidence_data = read_json(artifacts / "slr_evidence.json", {})
    quality = read_json(artifacts / "quality_check.json", {})
    meta = read_json(artifacts / "ui_meta.json", {})

    # --------------------------------------------------
    # 1. Recherche bibliographique
    # --------------------------------------------------
    papers = search.get("papers", [])
    search_meta = search.get("search", {})

    raw_results = search_meta.get("raw_results", run.get("flow", {}).get("identified", 0))
    unique_results = len(papers)

    sources_attempted = search_meta.get("sources_attempted", [])
    papers_with_abstract = sum(
        bool((p.get("abstract") or "").strip()) for p in papers
    )
    papers_with_doi = sum(bool(p.get("doi")) for p in papers)

    search_metrics = {
        "raw_results": raw_results,
        "unique_papers": unique_results,
        "duplicates_removed": max(0, raw_results - unique_results),
        "deduplication_rate": safe_rate(
            max(0, raw_results - unique_results), raw_results
        ),
        "sources_attempted": sources_attempted,
        "number_of_sources": len(sources_attempted),
        "papers_with_abstract": papers_with_abstract,
        "abstract_availability_rate": safe_rate(
            papers_with_abstract, unique_results
        ),
        "papers_with_doi": papers_with_doi,
        "doi_availability_rate": safe_rate(papers_with_doi, unique_results),
    }

    # --------------------------------------------------
    # 2. Screening
    # --------------------------------------------------
    final_decisions = decisions.get("decisions", [])

    included = sum(
        d.get("final_decision") == "include" for d in final_decisions
    )
    excluded = sum(
        d.get("final_decision") == "exclude" for d in final_decisions
    )

    pending = sum(
        bool(d.get("needs_human")) for d in screening
    )

    comparable = [
        d for d in screening
        if d.get("a_decision") and d.get("b_decision")
    ]

    labels_a = [d["a_decision"] for d in comparable]
    labels_b = [d["b_decision"] for d in comparable]

    agreements = sum(
        a == b for a, b in zip(labels_a, labels_b)
    )

    kappa = cohen_kappa(labels_a, labels_b)

    screening_metrics = {
        "screened": len(screening),
        "included": included,
        "excluded": excluded,
        "pending_human": pending,
        "inclusion_rate": safe_rate(included, len(screening)),
        "exclusion_rate": safe_rate(excluded, len(screening)),
        "pending_rate": safe_rate(pending, len(screening)),
        "comparable_rule_llm_decisions": len(comparable),
        "observed_agreement": safe_rate(agreements, len(comparable)),
        "cohen_kappa": round(kappa, 4) if kappa is not None else None,
        # Le kappa ci-dessus compare règles et LLM ; ici, le LLM face à l'humain (cas arbitrés seulement).
        "llm_vs_human": screening_vs_human(screening),
    }

    # --------------------------------------------------
    # 3. Accès aux documents
    # --------------------------------------------------
    documents = manifest.get("documents", [])

    downloaded = sum(
        d.get("status") == "downloaded" for d in documents
    )
    unavailable = sum(
        d.get("status") == "unavailable" for d in documents
    )
    duplicates_pdf = sum(
        d.get("status") == "duplicate" for d in documents
    )

    flow = run.get("flow", {})
    abstract_only = flow.get("abstract_only", 0) or 0
    fulltext_retrieved = flow.get("fulltext_retrieved", downloaded) or 0

    document_metrics = {
        "included_for_fulltext": flow.get("included", included),
        "fulltext_retrieved": fulltext_retrieved,
        "fulltext_unavailable": flow.get("fulltext_unavailable", unavailable),
        "duplicate_pdfs": flow.get("fulltext_duplicate", duplicates_pdf),
        "abstract_only": abstract_only,
        "fulltext_access_rate": safe_rate(
            fulltext_retrieved,
            flow.get("included", included)
        ),
    }

    # --------------------------------------------------
    # 4. Preuves et couverture des RQ
    # --------------------------------------------------
    evidence = evidence_data.get("evidence", [])
    rejected = evidence_data.get("rejected", [])

    questions = plan.get("questions", [])
    rq_ids = [
        q.get("identifier")
        for q in questions
        if q.get("identifier")
    ]

    evidence_by_rq = {rq: [] for rq in rq_ids}

    for item in evidence:
        rq = item.get("rq_id")
        if rq:
            evidence_by_rq.setdefault(rq, []).append(item)

    rq_rows = []
    covered_rqs = 0

    for rq in rq_ids:
        rq_evidence = evidence_by_rq.get(rq, [])
        fulltext_count = sum(
            item.get("source") == "fulltext" for item in rq_evidence
        )
        abstract_count = sum(
            item.get("source") == "abstract" for item in rq_evidence
        )

        is_covered = len(rq_evidence) > 0
        covered_rqs += int(is_covered)

        rq_rows.append({
            "research_question": rq,
            "evidence_count": len(rq_evidence),
            "fulltext_evidence": fulltext_count,
            "abstract_evidence": abstract_count,
            "evidence_backed": is_covered,
        })

    evidence_metrics = {
        "verified_evidence": len(evidence),
        "rejected_evidence": len(rejected),
        "fulltext_evidence": sum(
            item.get("source") == "fulltext" for item in evidence
        ),
        "abstract_evidence": sum(
            item.get("source") == "abstract" for item in evidence
        ),
        "abstract_evidence_rate": safe_rate(
            sum(item.get("source") == "abstract" for item in evidence),
            len(evidence)
        ),
        "research_questions_total": len(rq_ids),
        "research_questions_with_evidence": covered_rqs,
        "evidence_backed_rq_coverage": safe_rate(
            covered_rqs, len(rq_ids)
        ),
        "rq_coverage": rq_rows,
    }

    # Indicateurs du RAG, comparables d'un run à l'autre (impact des changements : docs/RAG_METRIQUES.md
    # pour le banc hors ligne, ces valeurs pour les runs réels).
    traces = evidence_data.get("traces", [])
    quotes_by_text: dict[str, set] = {}
    for item in evidence:
        quotes_by_text.setdefault(" ".join((item.get("text") or "").split()).casefold(), set()).add(item.get("rq_id"))
    downloaded_ids = {d.get("paper_id") for d in documents if d.get("status") == "downloaded"}
    fulltext_pairs = [t for t in traces if t.get("paper_id") in downloaded_ids]
    fulltext_answered = {(i.get("rq_id"), i.get("paper_id")) for i in evidence if i.get("source") == "fulltext"}
    evidence_metrics["rag"] = {
        "pairs_evaluated": len(traces),
        "abstained_pairs": sum(r.get("status") == "no_evidence" for r in rejected),
        "abstention_rate": safe_rate(sum(r.get("status") == "no_evidence" for r in rejected), len(traces)),
        "verification_rejections": sum(r.get("status") in {"rejected", "human_review"} for r in rejected),
        "duplicates_discarded": sum(r.get("status") == "duplicate" for r in rejected),
        "quotes_shared_across_rqs": sum(len(rqs) > 1 for rqs in quotes_by_text.values()),
        "evidence_per_fulltext_document": safe_rate(evidence_metrics["fulltext_evidence"], fulltext_retrieved),
        "fulltext_pairs": len(fulltext_pairs),
        "fulltext_pairs_with_evidence_rate": safe_rate(len(fulltext_answered), len(fulltext_pairs)),
        "budget_exhausted_rate": safe_rate(sum(t.get("status") == "budget_exhausted" for t in traces), len(traces)),
        "repaired_evidence": flow.get("evidence_repaired", 0) or 0,
    }
    # Taux de sélection / de rejet des propositions du LLM (mêmes définitions que le rapport et l'interface).
    behaviour = rag_behaviour(evidence_data, flow.get("evidence_repaired", 0) or 0)
    evidence_metrics["rag"].update({key: behaviour[key] for key in (
        "proposals", "proposal_selection_rate", "proposal_rejection_rate", "pair_selection_rate", "evidence_sections")})
    # Humain dans la boucle du RAG : cas soumis, cas tranchés sans redemander, auto-évaluation au moment du run.
    review = read_json(artifacts / "evidence_review_queue.json", {})
    evidence_metrics["human_in_the_loop"] = {
        "cases_submitted": len(review.get("cases", [])),
        "cases_decided_without_asking": len(review.get("applied", [])),
        "self_evaluation": review.get("self_evaluation"),
    }

    # --------------------------------------------------
    # 5. Qualité de la synthèse
    # --------------------------------------------------
    history = quality.get("history", [])
    last_quality = history[-1] if history else {}

    quality_metrics = {
        "final_verdict": flow.get("quality_verdict"),
        "final_score": flow.get("quality_score"),
        "quality_evaluations": len(history),
        "last_rq_coverage_reported": last_quality.get("rq_coverage"),
        "last_citation_validity": last_quality.get("citation_validity"),
        "last_faithfulness": last_quality.get("faithfulness"),
        "orchestration_status": (
            quality.get("status")
            or run.get("flow", {}).get("orchestration_status")
        ),
        "transitions": quality.get("transitions", []),
    }

    # --------------------------------------------------
    # 6. Efficacité et coûts d'exécution
    # --------------------------------------------------
    events_path = run_dir / "events.jsonl"
    events = []

    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    llm_calls = sum(e.get("kind") == "llm" for e in events)
    search_calls = sum(
        e.get("kind") == "tool" and e.get("status") == "done"
        for e in events
    )
    search_errors = sum(
        e.get("kind") == "tool" and e.get("status") == "error"
        for e in events
    )

    duration = meta.get("duration_s")

    if duration is None and events:
        timestamps = [
            e["t"] for e in events
            if isinstance(e.get("t"), (int, float))
        ]
        if len(timestamps) >= 2:
            duration = round(max(timestamps) - min(timestamps), 1)

    efficiency_metrics = {
        "duration_seconds": duration,
        "llm_calls": llm_calls,
        "search_calls_succeeded": search_calls,
        "search_calls_failed": search_errors,
        "cache": meta.get("cache"),
    }

    return {
        "run_name": run_dir.name,
        "topic": run.get("topic", search.get("topic", "")),
        "mode": run.get("mode"),
        "search": search_metrics,
        "screening": screening_metrics,
        "documents": document_metrics,
        "evidence": evidence_metrics,
        "quality": quality_metrics,
        "efficiency": efficiency_metrics,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Calcul des métriques d'une exécution SLR."
    )
    parser.add_argument(
        "run_dir",
        help="Chemin du dossier du run, par exemple runs/20261125-124700-live"
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()

    if not (run_dir / "artifacts" / "slr_run.json").exists():
        raise SystemExit(
            f"Artefact introuvable : {run_dir / 'artifacts' / 'slr_run.json'}"
        )

    metrics = calculate_metrics(run_dir)

    output_dir = run_dir / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "baseline_metrics.json"
    json_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    csv_path = output_dir / "baseline_metrics.csv"
    flat_rows = []

    for category, values in metrics.items():
        if isinstance(values, dict):
            for key, value in values.items():
                if key != "rq_coverage":
                    flat_rows.append({
                        "category": category,
                        "metric": key,
                        "value": json.dumps(value, ensure_ascii=False)
                        if isinstance(value, (dict, list))
                        else value
                    })

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["category", "metric", "value"]
        )
        writer.writeheader()
        writer.writerows(flat_rows)

    rq_path = output_dir / "rq_coverage.csv"
    with rq_path.open("w", newline="", encoding="utf-8-sig") as f:
        rows = metrics["evidence"]["rq_coverage"]
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "research_question",
                "evidence_count",
                "fulltext_evidence",
                "abstract_evidence",
                "evidence_backed",
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== MÉTRIQUES DE L'EXÉCUTION SLR ===")
    print(f"Sujet : {metrics['topic']}")
    print(f"Run   : {metrics['run_name']}")
    print(f"Articles uniques : {metrics['search']['unique_papers']}")
    print(f"Articles retenus : {metrics['screening']['included']}")
    print(f"Preuves vérifiées : {metrics['evidence']['verified_evidence']}")
    print(
        "Couverture réelle RQ : "
        f"{metrics['evidence']['research_questions_with_evidence']}/"
        f"{metrics['evidence']['research_questions_total']}"
    )
    print(f"Score qualité : {metrics['quality']['final_score']}")
    print(f"Verdict : {metrics['quality']['final_verdict']}")
    print(f"Appels LLM : {metrics['efficiency']['llm_calls']}")
    print(f"Durée (s) : {metrics['efficiency']['duration_seconds']}")

    print("\nFichiers générés :")
    print(json_path)
    print(csv_path)
    print(rq_path)


if __name__ == "__main__":
    main()
