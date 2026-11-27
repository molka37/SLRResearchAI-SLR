"""Teste UNIQUEMENT la génération de requêtes (aucune recherche, aucun screening, aucun autre agent).

    python scripts/run_query_planning.py --mock                      # réponse packagée, 0 appel, 0 jeton
    python scripts/run_query_planning.py --saved reponse.json        # rejoue une réponse LLM sauvegardée, 0 appel
    python scripts/run_query_planning.py --live                      # UN appel Groq contrôlé (clé dans .env)
    python scripts/run_query_planning.py --live --topic "..." --rq "..." --rq "..."

Sorties dans --out (défaut runs/query_planning/<horodatage>-<mode>/) : report.md, query_plan.json et,
en mode live, llm_response.json (rejouable ensuite avec --saved, donc sans reconsommer de quota).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slrresearch.protocol.query_planning.runner import (  # noqa: E402
    DEFAULT_MAX_LIVE_CALLS, DEFAULT_TOPIC, MOCK_FIXTURE, SavedResponseModel, build_live_model,
    load_decomposition, questions_from_texts, run_isolated, write_outputs,
)

DEFAULT_RQS = [
    "Does generative AI improve predictive failure prediction accuracy?",
    "What are the economic and operational impacts of generative AI compared with traditional predictive maintenance approaches?",
    "How can generative AI generate synthetic failure data to improve the robustness of predictive maintenance models?",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="réponse LLM packagée (tests/protocol/fixtures), aucun appel")
    mode.add_argument("--saved", type=Path, metavar="JSON", help="rejoue une décomposition sauvegardée, aucun appel")
    mode.add_argument("--live", action="store_true", help="un appel Groq réel (GROQ_API_KEY dans .env)")
    parser.add_argument("--topic", default=None, help=f"défaut : {DEFAULT_TOPIC!r}")
    parser.add_argument("--rq", action="append", default=None, help="question de recherche (répétable) ; défaut : les 3 RQ d'exemple")
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_LIVE_CALLS, help="plafond d'appels LLM en mode live (défaut 2 : structuré + repli JSON)")
    parser.add_argument("--out", type=Path, default=None, help="dossier de sortie")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    mode = "live" if args.live else "saved" if args.saved else "mock"
    topic = args.topic or DEFAULT_TOPIC
    questions = questions_from_texts(args.rq or DEFAULT_RQS)
    out_dir = args.out or ROOT / "runs" / "query_planning" / f"{datetime.now():%Y%m%d-%H%M%S}-{mode}"

    if mode == "live":
        try:
            model = build_live_model(args.max_calls)
        except ValueError as exc:  # clé manquante : aucun appel tenté
            print(f"Erreur : {exc}", file=sys.stderr)
            return 2
        print(f"Mode live : {args.max_calls} appel(s) LLM maximum, aucune relance silencieuse.")
    else:
        try:
            model = SavedResponseModel(load_decomposition(args.saved or MOCK_FIXTURE))
        except (OSError, ValueError) as exc:
            print(f"Erreur : fichier de décomposition illisible ou invalide : {exc}", file=sys.stderr)
            return 2

    run = run_isolated(topic, questions, model, mode, save_response=out_dir / "llm_response.json" if mode == "live" else None)
    paths = write_outputs(run, out_dir)
    plan = run.plan
    print(f"Statut : {'ÉCHEC — ' + run.error if run.error else 'ok'}")
    print(f"Appels LLM : {run.usage.calls}" + (f" · jetons : {run.usage.total_tokens}" if run.usage.reports_usage else " · jetons : non disponibles"))
    if plan:
        print(f"Requêtes : {len(plan.all_queries())} pour {len(plan.rq_plans)} RQ · avertissements : {sum(i.severity == 'warning' for i in plan.issues)}")
    print(f"Rapport : {paths['report']}\nJSON    : {paths['json']}")
    return 1 if run.error else 0


if __name__ == "__main__":
    sys.exit(main())
