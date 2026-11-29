"""Mesure le RAG sur le banc de référence et conserve le résultat (aucun appel LLM ni réseau).

    python scripts/evaluate_rag.py --label "lot 1 : requête anglaise"   # mesure + historique + docs/RAG_METRIQUES.md
    python scripts/evaluate_rag.py --dry-run                            # mesure seule, rien n'est enregistré
    python scripts/evaluate_rag.py --embeddings dense --hybrid --rerank --mmr 0.7 --label "..."   # lot 2

Les modèles denses (embeddings, reranker) sont chargés depuis le cache Hugging Face local, jamais téléchargés.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slrresearch.pipeline.rag_benchmark import build_setup, evaluate, load_history, record, write_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", help="nom du changement mesuré (obligatoire sauf avec --dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="affiche la mesure sans l'enregistrer")
    parser.add_argument("--embeddings", choices=["hashing", "dense"], default="hashing", help="embeddings évalués")
    parser.add_argument("--hybrid", action="store_true", help="1re recherche hybride BM25 + dense (RRF)")
    parser.add_argument("--rerank", action="store_true", help="reranking cross-encoder des meilleurs candidats")
    parser.add_argument("--rerank-pool", type=int, default=12, help="candidats rerankés (défaut 12)")
    parser.add_argument("--mmr", type=float, default=None, metavar="LAMBDA", help="diversité MMR (ex. 0.7)")
    parser.add_argument("--dense-queries", choices=["question", "all"], default="question",
                        help="requêtes données au modèle dense en hybride (défaut : la question seule)")
    parser.add_argument("--section-strength", type=float, default=1.0,
                        help="force du poids de section (0 = aucun, 1 = lot 1)")
    parser.add_argument("--rerank-cold", action="store_true", help="reranker sans cache (coût réel d'un run live)")
    parser.add_argument("--chunk-size", type=int, default=None, help="taille max d'un chunk en caractères (défaut 1200)")
    parser.add_argument("--memory", type=int, default=4, help="chunks gardés par l'agent entre ses recherches (défaut 4)")
    parser.add_argument("--dense-per-chunk", action="store_true", help="dense sur le chunk entier (défaut : max-sim par phrase)")
    args = parser.parse_args()
    if not args.dry_run and not args.label:
        parser.error("--label est obligatoire (ou --dry-run)")

    metrics = evaluate(setup=build_setup(args.embeddings, args.hybrid, args.rerank, args.rerank_pool, args.mmr,
                                         dense_queries=args.dense_queries,
                                         section_strength=args.section_strength,
                                         dense_sentence_level=not args.dense_per_chunk,
                                         memory_limit=args.memory,
                                         rerank_cold=args.rerank_cold, chunk_size=args.chunk_size))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    record(args.label, metrics)
    print(f"Historique mis à jour ; rapport : {write_report(load_history())}")


if __name__ == "__main__":
    main()
