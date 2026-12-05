"""Point d'entrée : produit une SLR en enchaînant TD01 → TD07.

    python run_slr.py --offline                      # rejoue les artefacts du cours
    python run_slr.py --live --topic "Mon sujet"     # LLM + API + PDF réels (.env)
    python run_slr.py --live --topic "Mon sujet" --resume-from screening   # reprend runs/latest au screening
"""

import argparse
import getpass
import shutil
import sys
from dataclasses import replace
from pathlib import Path

from slrresearch.core.config import Settings

from slrresearch.pipeline.slr_components import build_live_components, build_offline_components
from slrresearch.pipeline.checkpoint import RESUMABLE_STAGES, ResumeError
from slrresearch.pipeline.slr_pipeline import SLRConfig, run_slr

ROOT = Path(__file__).parent
DEFAULT_TOPIC = "Utilisation des LLM pour assister le screening des SLR"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="composants déterministes, aucun LLM ni réseau")
    mode.add_argument("--live", action="store_true", help="LLM/API/PDF réels selon .env")
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--workdir", type=Path, default=ROOT / "runs" / "latest")
    parser.add_argument("--include-terms", nargs="*", default=None, help="critères d'inclusion du screening A")
    parser.add_argument("--exclude-terms", nargs="*", default=None, help="critères d'exclusion du screening A")
    parser.add_argument("--interactive", action="store_true", help="live : arbitrage humain dans le terminal")
    parser.add_argument("--no-llm-screening", action="store_true", help="live : désactive le screening B (LLM)")
    parser.add_argument("--course-queries", action="store_true", help="live : garde les termes de recherche du TD02 (sujet du cours) au lieu de les dériver du sujet")
    parser.add_argument("--no-picoc", action="store_true",
                        help="screening sans PICOC : ni critères dans le prompt LLM, ni règle « population ET intervention » (comparaison)")
    parser.add_argument("--no-llm-alone", action="store_true",
                        help="screening : quand les règles n'ont aucun signal, toujours demander un humain (règle du TD05)")
    parser.add_argument("--no-llm-planner", action="store_true", help="live : planner déterministe")
    parser.add_argument("--no-llm-judge", action="store_true", help="live : TD08 sans juge LLM (règles seules)")
    parser.add_argument("--no-cache", action="store_true", help="live : désactive le cache disque des réponses LLM")
    parser.add_argument("--no-dense", action="store_true", help="live : RAG sans embeddings denses (BM25 seul)")
    parser.add_argument("--no-rerank", action="store_true", help="live : sans reranking cross-encoder (gagne ~2 s de CPU par paire notée)")
    parser.add_argument("--no-feedback", action="store_true",
                        help="live : sans recherche complémentaire quand la sélection ou les preuves manquent de matière")
    parser.add_argument("--compare-strategies", action="store_true",
                        help="live : génère les plans direct, CoT et ToT même quand le premier est déjà optimal (5 appels LLM de plus)")
    parser.add_argument("--max-llm-calls", type=int, default=None,
                        help="live : plafond d'appels LLM du run (hors cache) ; au-delà, le run se termine avec ce qu'il a")
    parser.add_argument("--resume-from", choices=RESUMABLE_STAGES,
                        help="reprend un run à cette étape : l'amont est rechargé (même corpus, textes déjà obtenus)")
    parser.add_argument("--resume-dir", type=Path, default=None,
                        help="run à reprendre (défaut : --workdir, repris sur place)")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "llm", help="live : dossier du cache LLM")
    return parser.parse_args()


def build_components(args, settings: Settings | None = None):
    if args.offline:
        return build_offline_components(ROOT / "data" / "course_artifacts")
    return build_live_components(
        settings,
        interactive=args.interactive,
        llm_screening=not args.no_llm_screening,
        llm_planner=not args.no_llm_planner,
        derive_concepts=not args.course_queries,
        llm_judge=not args.no_llm_judge,
        cache_dir=None if args.no_cache else args.cache_dir,
        dense_retrieval=not args.no_dense,
        rerank=not args.no_rerank,
        max_llm_calls=args.max_llm_calls,
        feedback=not args.no_feedback,
        compare_strategies=args.compare_strategies,
    )


def ask_new_key(quota: dict) -> str:
    """Quota du jour épuisé : propose de poursuivre avec une autre clé Groq (saisie masquée, jamais écrite sur disque)."""
    where = quota.get("resume_from")
    print()
    print("Quota Groq épuisé pour aujourd'hui : l'analyse s'est arrêtée proprement, rien n'est corrompu.")
    print(f"Détail : {quota.get('message', '')[:200]}")
    print(f"Avec une nouvelle clé, l'analyse reprendra à l'étape « {where} »." if where
          else "Avec une nouvelle clé, l'analyse sera relancée depuis le début (réponses déjà obtenues relues du cache).")
    if not sys.stdin.isatty():
        return ""
    return getpass.getpass("Nouvelle clé API Groq (Entrée pour arrêter) : ").strip()


def main():
    args = parse_args()
    components = build_components(args)
    kwargs = {}
    if args.include_terms is not None:
        kwargs["include_terms"] = set(args.include_terms)
    if args.exclude_terms is not None:
        kwargs["exclude_terms"] = set(args.exclude_terms)
    if args.no_picoc:
        kwargs["picoc_screening"] = False
    if args.no_llm_alone:
        kwargs["llm_alone_threshold"] = None
    if args.resume_from:
        kwargs.update(resume_from=args.resume_from, resume_dir=args.resume_dir)
    in_place = args.resume_from and (args.resume_dir is None or args.resume_dir.resolve() == args.workdir.resolve())
    if args.workdir.exists() and not in_place:  # une reprise sur place garde l'amont du run
        shutil.rmtree(args.workdir)
    while True:
        try:
            result = run_slr(SLRConfig(topic=args.topic, workdir=args.workdir, **kwargs), components)
        except ResumeError as exc:
            raise SystemExit(str(exc)) from None
        if result.quota is None or not (key := ask_new_key(result.quota)):
            break
        # Même run, autre clé : reprise sur place après la dernière étape terminée (ou depuis le début).
        components = build_components(args, replace(Settings(), groq_api_key=key))
        stage = result.quota.get("resume_from")
        kwargs.update(resume_from=stage, resume_dir=None)
        if stage is None:
            shutil.rmtree(args.workdir, ignore_errors=True)

    print(f"Statut : {result.status}" + (f" (arrêt : {result.halted_at})" if result.halted_at else ""))
    for stage in result.stages:
        print(f" - {stage['stage']}: {stage['status']}")
    print(f"Flux : {result.flow}")
    print(f"Rapport : {result.report_path}")
    if (args.workdir / "exports").exists():
        print(f"Références (BibTeX/RIS/CSV) : {args.workdir / 'exports'}")
    if (args.workdir / "prisma_flow.svg").exists():
        print(f"Diagramme PRISMA : {args.workdir / 'prisma_flow.svg'}")
    if components.llm_budget is not None:
        print(f"Budget LLM : {components.llm_budget.summary()}")
    cache = getattr(components.model, "cache", None)
    if cache is not None:
        print(f"Cache LLM : {cache.summary()}")
    if result.quota is not None:
        print("Quota Groq épuisé : relancez avec une autre clé (GROQ_API_KEY) et "
              + (f"--resume-from {result.quota['resume_from']}" if result.quota.get("resume_from") else "le même sujet"))


if __name__ == "__main__":
    main()
