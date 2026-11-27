"""Compare la génération de requêtes AVANT / APRÈS, sur le même sujet et les mêmes RQ (aucun autre agent).

    python scripts/compare_query_planning.py --live                 # appels Groq réels (2 + 2 au maximum)
    python scripts/compare_query_planning.py --replay DOSSIER       # rejoue les réponses sauvegardées, 0 appel
    ... --no-search                                                 # sans interroger OpenAlex

AVANT : `derive_concepts` + une requête unique par moteur. APRÈS : plan de requêtes par RQ.
Sortie : DOSSIER/comparison.md. La mesure OpenAlex (gratuite, sans LLM) compte les articles qui
correspondent à chaque requête : elle mesure le volume, PAS la pertinence.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import httpx  # noqa: E402

from run_query_planning import DEFAULT_RQS  # noqa: E402
from slrresearch.core.retry import call_with_retry  # noqa: E402
from slrresearch.pipeline.slr_pipeline import (  # noqa: E402
    derive_concepts, planned_searches, search_plan_stage,
)
from slrresearch.protocol.query_planning.runner import (  # noqa: E402
    DEFAULT_TOPIC, MeteredModel, SavedResponseModel, build_live_model, load_decomposition,
    questions_from_texts, run_isolated, write_outputs,
)


def old_concepts(topic, questions, out: Path, live: bool) -> tuple[dict, dict]:
    """Ancienne méthode. En live : même modèle non réglé que l'ancien pipeline, 2 appels au maximum."""
    saved = out / "old_concepts.json"
    if not live or saved.exists():  # déjà payé : on ne rappelle pas le LLM
        data = json.loads(saved.read_text(encoding="utf-8"))
        return data["concepts"], data["usage"]
    from slrresearch.core.config import Settings, build_model

    raw = build_model(Settings())
    raw.max_retries = 0
    model = MeteredModel(raw, max_calls=2)
    concepts = derive_concepts(model, topic, questions)
    usage = {"calls": model.usage.calls, "total_tokens": model.usage.total_tokens}
    saved.write_text(json.dumps({"concepts": concepts, "usage": usage}, ensure_ascii=False, indent=2), encoding="utf-8")
    return concepts, usage


def new_plan(topic, questions, out: Path, live: bool):
    saved = out / "llm_response.json"
    usage_file = out / "new_usage.json"
    model = build_live_model(2) if live else SavedResponseModel(load_decomposition(saved))
    run = run_isolated(topic, questions, model, "live" if live else "saved", save_response=saved if live else None)
    write_outputs(run, out / "new_plan")
    if live:
        usage = {"calls": run.usage.calls, "total_tokens": run.usage.total_tokens}
        usage_file.write_text(json.dumps(usage), encoding="utf-8")
    else:
        usage = json.loads(usage_file.read_text(encoding="utf-8"))
    if run.plan is None:
        raise SystemExit(f"Le plan de requêtes a échoué : {run.error}")
    return run.plan, usage


def openalex_measure(query: str, limit: int) -> dict:
    """Nombre total d'articles (titre + résumé) et premiers titres. Aucun LLM."""
    def fetch():
        response = httpx.get(
            "https://api.openalex.org/works",
            params={"filter": f"title_and_abstract.search:{query.replace(',', ' ')}", "per-page": limit},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    try:
        data = call_with_retry(fetch, max_attempts=4, base_delay=3.0)
    except httpx.HTTPError as exc:
        return {"count": None, "titles": [], "error": type(exc).__name__}
    finally:
        time.sleep(1.5)
    return {"count": data["meta"]["count"], "titles": [r.get("title") or "Sans titre" for r in data["results"]], "error": None}


def render(topic, questions, before: list[dict], after: list[dict], usages, plan, measures) -> str:
    lines = ["# Comparaison de la génération de requêtes : avant / après", "",
             f"- Sujet : {topic}"] + [f"- {q.identifier} : {q.question}" for q in questions]
    lines += ["", "## Coût LLM", "", "| | Appels | Jetons rapportés |", "|---|---:|---:|"]
    lines += [f"| {name} | {u['calls']} | {u['total_tokens']} |" for name, u in zip(("Avant", "Après"), usages)]
    for title, searches in (("AVANT", before), ("APRÈS", after)):
        lines += ["", f"## Requêtes exécutées — {title}"]
        for s in searches:
            lines += ["", f"**{s['tool']}** (au plus {s['limit']} résultats)"]
            lines += ["", "```", s["query"], "```"]
            m = measures.get(s["query"]) if s["tool"] == "openalex" else None
            if m and m["error"]:
                lines.append(f"Mesure OpenAlex indisponible : {m['error']}")
            elif m:
                lines.append(f"Articles correspondants dans OpenAlex : **{m['count']}**")
                lines += [f"- {t}" for t in m["titles"][: s["limit"]]]
    lines += ["", "## Plan complet (après) : requêtes par RQ", "", "| Requête | Concepts exigés | Concepts relâchés |", "|---|---|---|"]
    for q in plan.all_queries():
        exiged = q.essential_concepts + q.complementary_concepts + q.contextual_concepts
        lines.append(f"| {q.query_id} | {', '.join(exiged)} | {', '.join(q.relaxed_concepts) or '—'} |")
    lines += ["", "## Avertissements du validateur", ""]
    lines += [f"- [{i.code}] {i.query_id or i.rq_id or ''} {i.message}" for i in plan.issues] or ["- aucun"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="appels Groq réels (GROQ_API_KEY dans .env)")
    mode.add_argument("--replay", type=Path, metavar="DOSSIER", help="rejoue un essai précédent, 0 appel")
    parser.add_argument("--out", type=Path, help="avec --live : reprend ce dossier (ne repaie pas la partie AVANT)")
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--rq", action="append", help="question de recherche (répétable)")
    parser.add_argument("--no-search", action="store_true", help="ne pas interroger OpenAlex")
    args = parser.parse_args()

    out = args.replay or args.out or ROOT / "runs" / "query_planning" / f"{datetime.now():%Y%m%d-%H%M%S}-compare"
    out.mkdir(parents=True, exist_ok=True)
    questions = questions_from_texts(args.rq or DEFAULT_RQS)

    concepts, old_usage = old_concepts(args.topic, questions, out, args.live)
    old_artifact = search_plan_stage(args.topic, questions, concepts)
    # l'ancien pipeline lançait chaque moteur une fois, 10 résultats chacun
    before = [{"tool": t, "query": q, "limit": 10} for t, q in old_artifact.queries.items()]

    plan, usage = new_plan(args.topic, questions, out, args.live)
    after = planned_searches(search_plan_stage(args.topic, questions, query_plan=plan))

    measures = {}
    if not args.no_search:
        for s in [*before, *after]:
            if s["tool"] == "openalex" and s["query"] not in measures:
                measures[s["query"]] = openalex_measure(s["query"], s["limit"])

    report = out / "comparison.md"
    report.write_text(render(args.topic, questions, before, after, (old_usage, usage), plan, measures), encoding="utf-8")
    print(f"Appels LLM enregistrés pour ce dossier : {old_usage['calls'] + usage['calls']}" + (" (rejeu : 0 nouveau)" if args.replay else ""))
    print(f"Rapport : {report}\nRejouer sans appel : python scripts/compare_query_planning.py --replay \"{out}\"")


if __name__ == "__main__":
    main()
