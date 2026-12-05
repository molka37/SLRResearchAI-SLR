"""État d'un run et point de reprise entre étapes.

`RunState` remplace le dictionnaire `ctx` de `run_slr` : chaque étape lit et complète des champs typés.
Après chaque étape reprenable, `save_checkpoint` écrit `artifacts/checkpoint.json` : ce que les artefacts
JSON de l'étape ne contiennent pas (statut des RQ, concepts, statistiques du screening…) et l'état du flux
PRISMA et du journal à cette étape. `prepare_resume` vérifie qu'un run peut être repris à une étape, copie
les artefacts des étapes amont dans le nouveau dossier (un run repris reste autonome) et renvoie le point
de reprise ; le pipeline recharge alors l'amont au lieu de le recalculer.

Usage principal : après un arbitrage humain du screening, seule la suite est recalculée, sur le MÊME
corpus (une nouvelle recherche pouvait ramener d'autres articles que ceux que l'humain a jugés).
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - annotations seulement
    from slrresearch.pipeline.stages.evidence import EvidenceOutcome
    from slrresearch.pipeline.stages.screening import ScreeningOutcome
    from slrresearch.pipeline.stages.synthesis import SynthesisOutcome
    from slrresearch.pipeline.slr_quality import QualityOutcome
    from slrresearch.protocol.handoff import SearchPlanArtifact
    from slrresearch.rag.rag_artifacts import DocumentManifest
    from slrresearch.screening.artifacts import SearchArtifact

CHECKPOINT_FILE = "checkpoint.json"
CHECKPOINT_VERSION = "1.0"
STAGE_ORDER = ("framing", "search", "screening", "documents", "evidence", "synthesis")
# Étapes à partir desquelles un run peut être repris (tout ce qui précède est rechargé).
RESUMABLE_STAGES = ("search", "screening", "documents", "evidence")
STAGE_LABELS = {"framing": "cadrage", "search": "recherche", "screening": "sélection", "documents": "documents",
                "evidence": "preuves", "synthesis": "synthèse et contrôle qualité"}
# Artefacts produits par chaque étape (copiés pour l'amont, effacés pour l'aval d'une reprise sur place).
STAGE_ARTIFACTS = {
    "framing": ("search_plan.json",),
    "search": ("search_results.json",),
    "screening": ("screening_decisions.json", "human_review_queue.json", "screening_details.json"),
    "documents": ("document_manifest.json", "extracted_pages.json"),
    "evidence": ("slr_evidence.json", "evidence_review_queue.json"),
    "synthesis": ("synthesis_note.json", "quality_check.json", "slr_evidence_repairs.json"),
}


class ResumeError(ValueError):
    """Le run source ne permet pas la reprise demandée (point de reprise absent, sujet différent…)."""


@dataclass
class RunState:
    """État partagé d'un run, complété étape par étape (lu par le rapport final)."""

    topic: str
    mode: str
    flow: dict = field(default_factory=dict)
    stages: list[dict] = field(default_factory=list)
    # Cadrage
    questions: list = field(default_factory=list)
    question_status: str | None = None
    repair_attempts: int = 0
    concepts: dict | None = None
    plan: SearchPlanArtifact | None = None
    include_terms: set[str] = field(default_factory=set)
    # Recherche
    search: SearchArtifact | None = None
    search_errors: list[str] = field(default_factory=list)
    # Sélection
    screening: ScreeningOutcome | None = None
    included_ids: list[str] = field(default_factory=list)
    # Documents
    manifest: DocumentManifest | None = None
    lineage: dict | None = None
    documents: list = field(default_factory=list)
    abstract_ids: set[str] = field(default_factory=set)
    reusable_pages: dict[str, list[str]] = field(default_factory=dict)  # textes déjà obtenus par le run source
    # Preuves
    retrieval_queries: dict[str, list[str]] = field(default_factory=dict)
    evidence: EvidenceOutcome | None = None
    evidence_payload: dict | None = None
    review: tuple | None = None
    # Synthèse et qualité
    synthesis: SynthesisOutcome | None = None
    quality: QualityOutcome | None = None
    final_evidence: list = field(default_factory=list)
    # Sorties
    exports: dict | None = None
    prisma: str | None = None
    halted_at: str | None = None
    resumed: dict | None = None  # {"stage": ..., "source": ...} quand le run reprend un run précédent
    quota: dict | None = None  # quota LLM épuisé : {"stage", "resume_from", "message"} (reprise avec une autre clé)
    feedback: list[dict] = field(default_factory=list)  # tours de recherche complémentaire (stages/feedback.py)
    # Journal unique : chaque entrée de `stages` est aussi publiée (événement `stage_log` d'events.jsonl).
    on_log: Callable[[dict], None] | None = field(default=None, repr=False)

    def log(self, name: str, status: str, **detail) -> None:
        entry = {"stage": name, "status": status, **detail}
        self.stages.append(entry)
        if self.on_log is not None:
            self.on_log(entry)

    @property
    def papers_by_id(self) -> dict:
        return {p.id: p for p in self.search.papers} if self.search else {}


def save_checkpoint(artifacts: Path, run: RunState, stage: str, data: dict | None = None, *,
                    log: list[dict] | None = None) -> None:
    """Ajoute l'étape `stage` (terminée) au point de reprise : données propres + flux et journal à cet instant.

    Les étapes suivantes déjà enregistrées sont retirées (elles seront réécrites). `log` remplace le journal
    courant quand l'étape est ré-enregistrée plus tard (rétroaction) : sans les entrées des étapes suivantes.
    """
    path = artifacts / CHECKPOINT_FILE
    checkpoint = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if stage == STAGE_ORDER[0] or checkpoint.get("topic") != run.topic:
        checkpoint = {"schema_version": CHECKPOINT_VERSION, "topic": run.topic, "mode": run.mode,
                      "completed": [], "stages": {}}
    completed = [s for s in checkpoint["completed"] if STAGE_ORDER.index(s) < STAGE_ORDER.index(stage)]
    checkpoint["completed"] = [*completed, stage]
    checkpoint["stages"] = {s: v for s, v in checkpoint["stages"].items() if s in completed}
    checkpoint["stages"][stage] = {"data": data or {}, "flow": dict(run.flow),
                                   "log": list(run.stages if log is None else log)}
    path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")


def _same_topic(a: str, b: str) -> bool:
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


def resume_problem(source: Path, stage: str, topic: str, mode: str) -> str | None:
    """Raison pour laquelle `source` ne peut pas être repris à `stage` ; None si la reprise est possible."""
    if stage not in RESUMABLE_STAGES:
        return f"étape de reprise inconnue « {stage} » (possibles : {', '.join(RESUMABLE_STAGES)})"
    path = Path(source) / "artifacts" / CHECKPOINT_FILE
    if not path.exists():
        return f"aucun point de reprise dans {source} (run antérieur à la reprise ou interrompu au cadrage)"
    try:
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return f"point de reprise illisible : {path}"
    if checkpoint.get("schema_version") != CHECKPOINT_VERSION:
        return f"version de point de reprise non prise en charge : {checkpoint.get('schema_version')}"
    if not _same_topic(checkpoint.get("topic", ""), topic):
        return "le sujet diffère de celui du run source"
    if checkpoint.get("mode") != mode:
        return f"mode différent du run source ({checkpoint.get('mode')} ≠ {mode})"
    upstream = STAGE_ORDER[:STAGE_ORDER.index(stage)]
    missing = [s for s in upstream if s not in checkpoint.get("completed", [])]
    if missing:
        return f"le run source n'a pas terminé : {', '.join(STAGE_LABELS[s] for s in missing)}"
    absent = [name for s in upstream for name in STAGE_ARTIFACTS[s] if not (Path(source) / "artifacts" / name).exists()]
    if absent:
        return f"artefacts manquants dans le run source : {', '.join(absent)}"
    return None


def latest_resume_stage(source: Path, topic: str, mode: str) -> str | None:
    """Étape reprenable la plus avancée de `source` (None : rien à reprendre, il faut tout relancer).

    Sert après un arrêt en cours de route (quota LLM épuisé) : on reprend juste après la dernière étape terminée.
    """
    for stage in reversed(RESUMABLE_STAGES):
        if resume_problem(source, stage, topic, mode) is None:
            return stage
    return None


def prepare_resume(source: Path, workdir: Path, stage: str, topic: str, mode: str) -> dict:
    """Vérifie la reprise, prépare `workdir/artifacts` et renvoie le point de reprise du run source."""
    if problem := resume_problem(source, stage, topic, mode):
        raise ResumeError(f"Reprise impossible : {problem}.")
    source_artifacts = Path(source) / "artifacts"
    checkpoint = json.loads((source_artifacts / CHECKPOINT_FILE).read_text(encoding="utf-8"))
    artifacts = Path(workdir) / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    start = STAGE_ORDER.index(stage)
    if source_artifacts.resolve() == artifacts.resolve():
        # Reprise sur place : les artefacts de l'aval vont être recalculés, on retire les anciens
        # (les textes déjà téléchargés sont mis de côté pour l'étape documents).
        for s in STAGE_ORDER[start:]:
            for name in STAGE_ARTIFACTS[s]:
                if s == "documents" and (artifacts / name).exists():
                    (artifacts / name).replace(artifacts / f"source_{name}")
                else:
                    (artifacts / name).unlink(missing_ok=True)
        (Path(workdir) / "prisma_flow.svg").unlink(missing_ok=True)
    else:
        for s in STAGE_ORDER[:start]:
            for name in STAGE_ARTIFACTS[s]:
                shutil.copy2(source_artifacts / name, artifacts / name)
        # Les textes déjà téléchargés par le run source restent disponibles pour l'étape documents.
        if start <= STAGE_ORDER.index("documents"):
            for name in STAGE_ARTIFACTS["documents"]:
                if (source_artifacts / name).exists():
                    shutil.copy2(source_artifacts / name, artifacts / f"source_{name}")
        upstream = {s: checkpoint["stages"][s] for s in STAGE_ORDER[:start]}
        (artifacts / CHECKPOINT_FILE).write_text(json.dumps(
            {**checkpoint, "completed": list(upstream), "stages": upstream}, ensure_ascii=False, indent=2), encoding="utf-8")
    return checkpoint


def reusable_pages(artifacts: Path) -> dict[str, list[str]]:
    """Textes intégraux déjà obtenus par le run source (`paper_id → pages`), pour ne pas les retélécharger."""
    manifest_path, pages_path = artifacts / "source_document_manifest.json", artifacts / "source_extracted_pages.json"
    if not (manifest_path.exists() and pages_path.exists()):
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pages = json.loads(pages_path.read_text(encoding="utf-8"))
    return {d["paper_id"]: pages[d["extracted_pages_key"]] for d in manifest.get("documents", [])
            if d.get("status") == "downloaded" and d.get("extracted_pages_key") in pages}


def discard_reusable_pages(artifacts: Path) -> None:
    """Copies du run source mises de côté pour l'étape documents : inutiles une fois l'étape refaite."""
    for name in STAGE_ARTIFACTS["documents"]:
        (artifacts / f"source_{name}").unlink(missing_ok=True)
