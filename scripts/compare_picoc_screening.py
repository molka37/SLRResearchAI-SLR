"""Compare le screening LLM SANS / AVEC les critères PICOC, sur le corpus d'un run existant (aucun autre agent).

    python scripts/compare_picoc_screening.py --live --run runs/<run>        # 2 × N appels Groq (plafonnés)
    python scripts/compare_picoc_screening.py --replay DOSSIER               # relit les décisions sauvegardées, 0 appel

Le corpus (search_results.json) et le filtre à règles A sont ceux du run source ; seul le prompt du screening B
change. Le PICOC est dérivé d'une décomposition Groq enregistrée (0 appel). Les décisions B du run source
servent de 2e tirage SANS PICOC : leur écart avec la variante SANS mesure le bruit propre au LLM.
Sans décision humaine, rien ne dit quelle variante a raison : on mesure l'accord A/B, les cas renvoyés à
l'humain et les décisions qui changent (à relire). Sortie : DOSSIER/comparison.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slrresearch.core.picoc import Picoc  # noqa: E402
from slrresearch.pipeline.slr_pipeline import screening_stage  # noqa: E402
from slrresearch.protocol.handoff import load_search_plan  # noqa: E402
from slrresearch.protocol.query_planning import build_query_plan, picoc_from_plan  # noqa: E402
from slrresearch.protocol.query_planning.runner import SavedResponseModel, load_decomposition  # noqa: E402
from slrresearch.protocol.search_plan import ResearchQuestion  # noqa: E402
from slrresearch.reporting.agreement import cohen_kappa  # noqa: E402
from slrresearch.screening.artifacts import load_search_artifact  # noqa: E402
from slrresearch.screening.llm_screening_agent import LLMScreeningDecision  # noqa: E402

DEFAULT_RUN = ROOT / "runs" / "20261125-134636-live"
DEFAULT_DECOMPOSITION = ROOT / "tests" / "protocol" / "fixtures" / "pdm_live_gpt_oss_20b.json"
VARIANTS = ("sans_picoc", "avec_picoc")


def criteria_from_run(details: list[dict]) -> set[str]:
    """Termes d'inclusion du filtre A tels que le run source les a appliqués (lus dans ses justifications)."""
    prefix = "Critère d'inclusion détecté : "
    return {r[len(prefix):] for d in details for r in d["a_reasons"] if r.startswith(prefix)}


def build_picoc(run_dir: Path, decomposition: Path) -> Picoc:
    plan = load_search_plan(run_dir / "artifacts" / "search_plan.json")
    if plan.picoc is not None:
        return plan.picoc
    questions = [ResearchQuestion(identifier=q.identifier, question=q.question) for q in plan.questions]
    return picoc_from_plan(build_query_plan(SavedResponseModel(load_decomposition(decomposition)), plan.topic, questions))


def run_live(run_dir: Path, out: Path, picoc: Picoc, include: set[str], exclude: set[str], max_calls: int) -> None:
    from slrresearch.core.budget import CallBudget
    from slrresearch.core.cache import DiskCache
    from slrresearch.core.config import Settings, build_model
    from slrresearch.core.llm import JsonFallbackModel

    papers = load_search_artifact(run_dir / "artifacts" / "search_results.json").papers
    topic = load_search_plan(run_dir / "artifacts" / "search_plan.json").topic
    # Cache propre à la comparaison : tirages frais (pas les réponses du run source), jamais payés deux fois.
    model = JsonFallbackModel(build_model(Settings()), cache=DiskCache(out / "llm_cache"), budget=CallBudget(max_calls))
    for variant in VARIANTS:
        if (out / f"{variant}.json").exists():
            continue
        outcome = screening_stage(papers, topic, include, exclude, llm_model=model,
                                  picoc=picoc if variant == "avec_picoc" else None)
        (out / f"{variant}.json").write_text(json.dumps(outcome.details, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{variant} : {outcome.stats}")


def summary(details: list[dict]) -> dict:
    pairs = [(d["a_decision"], d["b_decision"]) for d in details if d["b_decision"] is not None]
    kappa = cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])
    return {
        "n": len(details),
        "b": Counter(d["b_decision"] or "erreur" for d in details),
        "accord_ab": sum(a == b for a, b in pairs),
        "kappa_ab": None if kappa is None else round(kappa, 3),
        "humain": sum(bool(d["needs_human"]) for d in details),
        "auto": sum(not d["needs_human"] for d in details),
        "erreurs": sum(bool(d.get("b_error")) for d in details),
    }


def flips(left: list[dict], right: list[dict]) -> list[tuple[dict, dict]]:
    by_id = {d["paper_id"]: d for d in right}
    return [(d, by_id[d["paper_id"]]) for d in left if d["b_decision"] != by_id[d["paper_id"]]["b_decision"]]


class ReplayLLM:
    """Rejoue les réponses LLM enregistrées (id → décision complète) derrière `with_structured_output`."""

    def __init__(self, responses: dict[str, dict]):
        self.responses = responses

    def with_structured_output(self, schema):
        responses = self.responses

        class Structured:
            def invoke(self, messages):
                lines = messages[1].content.splitlines()
                pid = next(line.split(": ", 1)[1] for line in lines if line.startswith("Identifiant"))
                return LLMScreeningDecision.model_validate(responses[pid])

        return Structured()


def saved_responses(out: Path, variant: str) -> dict[str, dict]:
    """Réponses complètes (`llm_responses.json`) ; à défaut, reconstruites depuis les détails du screening."""
    path = out / "llm_responses.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))[variant]
    details = json.loads((out / f"{variant}.json").read_text(encoding="utf-8"))
    return {d["paper_id"]: {"paper_id": d["paper_id"], "decision": d["b_decision"], "confidence": d["b_confidence"],
                            "reasons": d["b_reasons"], "evidence": d["b_evidence"],
                            "needs_human_review": bool(d.get("b_needs_human"))} for d in details}


# (nom, réponses LLM rejouées, filtre A « population ET intervention », seuil du LLM seul)
RULE_CONFIGS = [
    ("TD05 (avant PICOC)", "sans_picoc", False, None),
    ("PICOC dans le prompt seulement", "avec_picoc", False, None),
    ("PICOC prompt + LLM seul si A s'abstient", "avec_picoc", False, 0.80),
    ("PICOC complet : prompt + A « P ET I » + LLM seul (défaut)", "avec_picoc", True, 0.80),
    ("`--no-picoc` : TD05 + LLM seul", "sans_picoc", False, 0.80),
]


def _replay(papers, topic, include, exclude, out, picoc, variant, rule, threshold):
    return screening_stage(papers, topic, include, exclude, llm_model=ReplayLLM(saved_responses(out, variant)),
                           picoc=picoc if variant == "avec_picoc" else None, picoc_rule=rule,
                           rule_include_terms=set(), llm_alone_threshold=threshold, max_workers=1)


def rules_replay(out: Path, run_dir: Path, picoc: Picoc, include: set[str], titles: dict[str, str]) -> list[str]:
    """Rejoue les règles de décision dans le vrai `screening_stage` avec les réponses LLM enregistrées : 0 appel.
    Le prompt LLM garde les mots-clés indicatifs du run source ; le filtre A « P ET I » n'a aucun terme seul."""
    papers = load_search_artifact(run_dir / "artifacts" / "search_results.json").papers
    topic = load_search_plan(run_dir / "artifacts" / "search_plan.json").topic
    meta = json.loads((run_dir / "artifacts" / "ui_meta.json").read_text(encoding="utf-8"))
    exclude = set(meta["options"]["exclude_terms"])
    lines = ["", "## Règles de décision rejouées (réponses LLM enregistrées, 0 appel)", "",
             "| Configuration | Auto | dont LLM seul | Humain | Inclus auto | Exclus auto |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, variant, rule, threshold in RULE_CONFIGS:
        s = _replay(papers, topic, include, exclude, out, picoc, variant, rule, threshold).stats
        lines.append(f"| {name} | {s['automatic']}/{s['screened']} | {s['llm_alone']} | "
                     f"{s['pending']}/{s['screened']} | {s['included']} | {s['excluded']} |")
    default = _replay(papers, topic, include, exclude, out, picoc, "avec_picoc", True, 0.80)
    lines += ["", "Configuration par défaut, article par article :", "",
              "| Article | Titre | A | LLM | Décision | Par |", "|---|---|---|---|---|---|"]
    for d in default.details:
        by = {"llm_alone": "LLM seul", "agreement": "accord A/LLM"}.get(d["auto_rule"], "humain (en attente)")
        lines.append(f"| `{d['paper_id']}` | {titles.get(d['paper_id'], '')[:70]} | {d['a_decision']} | "
                     f"{d['b_decision']} | {d['final_decision'] or '—'} | {by} |")
    return lines


def render(out: Path, run_dir: Path, picoc: Picoc, include: set[str]) -> str:
    data = {v: json.loads((out / f"{v}.json").read_text(encoding="utf-8")) for v in VARIANTS}
    source = json.loads((run_dir / "artifacts" / "screening_details.json").read_text(encoding="utf-8"))
    titles = {p.id: p.title for p in load_search_artifact(run_dir / "artifacts" / "search_results.json").papers}
    stats = {"run source (sans PICOC, 1er tirage)": summary(source),
             "sans PICOC (2e tirage)": summary(data["sans_picoc"]), "avec PICOC": summary(data["avec_picoc"])}
    lines = [f"# Screening LLM sans / avec PICOC — {datetime.now():%Y-%m-%d %H:%M}", "",
             f"Corpus : `{run_dir.name}` ({stats['avec PICOC']['n']} articles), filtre A identique "
             f"(inclusion : {', '.join(sorted(include))}).", "", "Critères PICOC transmis :", "",
             picoc.screening_criteria(), "",
             "| Variante | B include | B exclude | B uncertain | Accord A/B | κ A/B | Auto | Humain | Erreurs |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in stats.items():
        n = s["n"] - s["erreurs"]
        lines.append(f"| {name} | {s['b']['include']} | {s['b']['exclude']} | {s['b']['uncertain']} | "
                     f"{s['accord_ab']}/{n} | {s['kappa_ab'] if s['kappa_ab'] is not None else '—'} | "
                     f"{s['auto']}/{s['n']} | {s['humain']}/{s['n']} | {s['erreurs']} |")
    noise, effect = flips(source, data["sans_picoc"]), flips(data["sans_picoc"], data["avec_picoc"])
    lines += ["", f"Décisions B qui changent entre deux tirages SANS PICOC (bruit du LLM) : {len(noise)}/{len(source)}.",
              f"Décisions B qui changent SANS → AVEC PICOC : {len(effect)}/{len(source)}.", ""]
    if effect:
        lines += ["| Article | Titre | Sans PICOC | Avec PICOC | Raison avec PICOC |", "|---|---|---|---|---|"]
        for before, after in effect:
            reason = " ; ".join(after["b_reasons"])[:220].replace("|", "/")
            lines.append(f"| `{before['paper_id']}` | {titles.get(before['paper_id'], '')[:90]} | "
                         f"{before['b_decision'] or 'erreur'} | {after['b_decision'] or 'erreur'} | {reason} |")
    if noise:
        lines += ["", "Changements entre les deux tirages sans PICOC : "
                  + ", ".join(f"`{a['paper_id']}` {a['b_decision'] or 'erreur'}→{b['b_decision'] or 'erreur'}" for a, b in noise) + "."]
    lines += rules_replay(out, run_dir, picoc, include, titles)
    lines += ["", "Aucune décision humaine sur ce corpus : ces chiffres décrivent le comportement du screening, "
              "pas sa justesse. Les articles qui changent sont à relire pour trancher."]
    text = "\n".join(lines) + "\n"
    (out / "comparison.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="appels Groq réels (2 × N articles, plafonnés)")
    mode.add_argument("--replay", type=Path, help="dossier d'une comparaison déjà payée : 0 appel")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="run source (corpus et filtre A)")
    parser.add_argument("--decomposition", type=Path, default=DEFAULT_DECOMPOSITION,
                        help="décomposition Groq enregistrée (si le plan du run n'a pas de PICOC)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-calls", type=int, default=60)
    args = parser.parse_args()
    out = args.replay or args.out or ROOT / "runs" / "picoc_screening" / f"{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    picoc = build_picoc(args.run, args.decomposition)
    source = json.loads((args.run / "artifacts" / "screening_details.json").read_text(encoding="utf-8"))
    include = criteria_from_run(source)
    exclude = set(json.loads((args.run / "artifacts" / "ui_meta.json").read_text(encoding="utf-8"))["options"]["exclude_terms"])
    if args.live:
        run_live(args.run, out, picoc, include, exclude, args.max_calls)
    print(render(out, args.run, picoc, include))
    print(f"Rejouer sans appel : python scripts/compare_picoc_screening.py --replay \"{out}\" --run \"{args.run}\"")


if __name__ == "__main__":
    main()
