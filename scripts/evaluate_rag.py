"""Mesure le RAG sur le banc de référence et conserve le résultat (aucun appel LLM ni réseau).

    python scripts/evaluate_rag.py --label "lot 1 : requête anglaise"   # mesure + historique + docs/RAG_METRIQUES.md
    python scripts/evaluate_rag.py --dry-run                            # mesure seule, rien n'est enregistré
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slrresearch.pipeline.rag_benchmark import evaluate, load_history, record, write_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", help="nom du changement mesuré (obligatoire sauf avec --dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="affiche la mesure sans l'enregistrer")
    args = parser.parse_args()
    if not args.dry_run and not args.label:
        parser.error("--label est obligatoire (ou --dry-run)")

    metrics = evaluate()
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    record(args.label, metrics)
    print(f"Historique mis à jour ; rapport : {write_report(load_history())}")


if __name__ == "__main__":
    main()
