"""Service de l'interface : exécuter, suivre, charger, rejouer et exporter des analyses.

Aucune dépendance à Streamlit : tout est testable en ligne de commande.
Chaque analyse vit dans son propre dossier `runs/<horodatage>-<mode>/` (rien n'est écrasé).
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
import zipfile
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from slrresearch.core.config import Settings
from slrresearch.pipeline.slr_components import build_live_components, build_offline_components
from slrresearch.pipeline.checkpoint import STAGE_LABELS, resume_problem
from slrresearch.pipeline.slr_pipeline import SLRConfig, ScriptedArbiter, run_slr
from slrresearch.core.feedback import HumanDecision
from slrresearch.pipeline.human_feedback import ReviewPolicy, feedback_metrics, feedback_store
from slrresearch.search.tools import SearchTool, ToolRegistry
from slrresearch.ui.events import EventLog, read_events

ROOT = Path(__file__).resolve().parents[2]
# Jeu de données de test utilisé uniquement par le mode « offline » (tests, CI) : jamais proposé dans l'interface.
OFFLINE_TOPIC = "Utilisation des LLM pour assister le screening des SLR"
CACHE_DIR = ROOT / ".cache" / "llm"
SOURCE_LABELS = {"openalex": "OpenAlex", "crossref": "Crossref", "semantic_scholar": "Semantic Scholar"}


def runs_root() -> Path:
    return Path(os.getenv("SLR_RUNS_DIR") or ROOT / "runs")


def split_terms(text: str) -> list[str]:
    return [t.strip() for t in (text or "").replace(";", ",").split(",") if t.strip()]


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Chargement d'un run
# ---------------------------------------------------------------------------


@dataclass
class RunData:
    path: Path
    run: dict = field(default_factory=dict)
    plan: dict = field(default_factory=dict)
    search: dict = field(default_factory=dict)
    details: list = field(default_factory=list)
    pending: list = field(default_factory=list)
    decisions: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    writing: dict = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)
    review: dict = field(default_factory=dict)  # humain dans la boucle du RAG (cas, décisions rejouées, auto-évaluation)
    meta: dict = field(default_factory=dict)
    report: str = ""

    @property
    def topic(self) -> str:
        return self.run.get("topic", "")

    @property
    def mode(self) -> str:
        return self.run.get("mode", "offline")

    @property
    def halted_at(self):
        value = self.run.get("halted_at")
        return None if value in (None, "None", "") else value

    @property
    def status(self) -> str:
        return "halted" if self.halted_at else "completed"

    @property
    def quota(self) -> dict | None:
        """Quota LLM épuisé pendant ce run : {"stage", "resume_from", "message"} ; None sinon."""
        return self.run.get("quota") or None

    @property
    def flow(self) -> dict:
        return self.run.get("flow", {})

    @property
    def stages(self) -> list:
        return self.run.get("stages", [])

    @property
    def provenance(self) -> dict:
        return self.run.get("provenance", {})

    @property
    def papers(self) -> list:
        return self.search.get("papers", [])

    @property
    def papers_by_id(self) -> dict:
        return {p["id"]: p for p in self.papers}

    @property
    def questions(self) -> list:
        return self.plan.get("questions", [])

    @property
    def exports(self) -> dict[str, Path]:
        """Exports de références (BibTeX / RIS / CSV) produits par slrresearch.reporting."""
        folder = self.path / "exports"
        return {f.name: f for f in sorted(folder.iterdir()) if f.is_file()} if folder.exists() else {}

    @property
    def prisma_svg(self) -> str:
        """Diagramme PRISMA 2020 (SVG) produit par slrresearch.reporting.prisma."""
        file = self.path / "prisma_flow.svg"
        return file.read_text(encoding="utf-8") if file.exists() else ""

    @property
    def human_decisions(self) -> dict:
        return {k: tuple(v) for k, v in self.meta.get("human_decisions", {}).items()}


def load_run(path: str | Path) -> RunData:
    """Charge un run ; un artefact absent (run arrêté tôt) donne simplement une valeur vide."""
    path = Path(path)
    art = path / "artifacts"
    report_path = path / "slr_report.md"
    return RunData(
        path=path,
        run=_read_json(art / "slr_run.json", {}),
        plan=_read_json(art / "search_plan.json", {}),
        search=_read_json(art / "search_results.json", {}),
        details=_read_json(art / "screening_details.json", []),
        pending=_read_json(art / "human_review_queue.json", []),
        decisions=_read_json(art / "screening_decisions.json", {}),
        evidence=_read_json(art / "slr_evidence.json", {}),
        quality=_read_json(art / "quality_check.json", {}),
        writing=_read_json(art / "synthesis_note.json", {}),
        manifest=_read_json(art / "document_manifest.json", {}),
        review=_read_json(art / "evidence_review_queue.json", {}),
        meta=_read_json(art / "ui_meta.json", {}),
        report=report_path.read_text(encoding="utf-8") if report_path.exists() else "",
    )


def list_runs(root: Path | None = None) -> list[Path]:
    """Analyses terminées (slr_run.json présent), de la plus récente à la plus ancienne."""
    root = root or runs_root()
    if not root.exists():
        return []
    found = [d for d in root.iterdir() if (d / "artifacts" / "slr_run.json").exists()]
    return sorted(found, key=lambda d: (d / "artifacts" / "slr_run.json").stat().st_mtime, reverse=True)


def describe_run(path: Path) -> str:
    run = _read_json(path / "artifacts" / "slr_run.json", {})
    when = datetime.fromtimestamp((path / "artifacts" / "slr_run.json").stat().st_mtime).strftime("%d/%m %H:%M")
    state = "arrêtée" if run.get("halted_at") not in (None, "None", "") else "terminée"
    topic = " ".join(str(run.get("topic", path.name)).split())
    topic = topic if len(topic) <= 48 else topic[:47].rstrip() + "…"
    return f"{topic} · {when} · {state}"


def new_run_dir(mode: str, root: Path | None = None) -> Path:
    root = root or runs_root()
    base = f"{datetime.now():%Y%m%d-%H%M%S}-{mode}"
    path, n = root / base, 2
    while path.exists():
        path, n = root / f"{base}-{n}", n + 1
    path.mkdir(parents=True)
    return path


# ---------------------------------------------------------------------------
# Exécution
# ---------------------------------------------------------------------------


def execute_run(
    *,
    mode: str,
    topic: str,
    workdir: Path,
    include_terms: list[str] | None = None,
    exclude_terms: list[str] | None = None,
    llm_screening: bool = True,
    llm_planner: bool = True,
    llm_judge: bool = True,
    derive_concepts: bool = True,
    use_cache: bool = True,
    human_decisions: dict | None = None,
    evidence_decisions: list[dict] | None = None,
    parent: str | None = None,
    resume_from: str | None = None,
    api_key: str | None = None,
    reason: str | None = None,
) -> Path:
    """Lance le pipeline dans `workdir`. `human_decisions` : {paper_id: (décision, justification)}.

    Avec `parent` et `resume_from`, l'analyse reprend le run `parent` à cette étape : l'amont (même corpus,
    textes déjà téléchargés) est rechargé au lieu d'être recalculé. Si la reprise est impossible (run
    antérieur sans point de reprise…), l'analyse est relancée en entier et la raison est notée dans `ui_meta.json`.
    """
    human = {k: (v[0], v[1]) for k, v in (human_decisions or {}).items()}
    started = time.time()
    events = EventLog(workdir / "events.jsonl")
    kwargs: dict = {}
    if mode == "offline":
        topic = OFFLINE_TOPIC
        components = build_offline_components(ROOT / "data" / "course_artifacts")
        if human:  # les décisions de l'utilisateur priment sur celles du jeu enregistré
            components.arbiter = ScriptedArbiter({**components.arbiter.decisions, **human})
        if include_terms:
            kwargs["include_terms"] = set(include_terms)
        if exclude_terms:
            kwargs["exclude_terms"] = set(exclude_terms)
    else:
        settings = replace(Settings(), groq_api_key=api_key) if api_key else Settings()
        components = build_live_components(
            settings, llm_screening=llm_screening, llm_planner=llm_planner, derive_concepts=derive_concepts,
            llm_judge=llm_judge, cache_dir=CACHE_DIR if use_cache else None,
        )
        if human:
            components.arbiter = ScriptedArbiter(human)
        # Le filtre à règles part des termes du sujet (dérivés par l'agent de cadrage) ; rien n'est imposé par défaut.
        kwargs.update(include_terms=set(include_terms or []), exclude_terms=set(exclude_terms or []), auto_terms=True)
    # Humain dans la boucle du RAG : les nouvelles décisions rejoignent la mémoire, rejouée par chaque analyse.
    store = feedback_store(runs_root() / "rag_feedback.jsonl")
    store.add([HumanDecision.model_validate(d) for d in (evidence_decisions or [])])
    components.review_policy = ReviewPolicy.from_store(store)
    resume_fallback = None
    if parent and resume_from:
        source = runs_root() / parent
        if (resume_fallback := resume_problem(source, resume_from, topic, components.mode)) is None:
            kwargs.update(resume_from=resume_from, resume_dir=source)
        else:
            resume_from = None
    instrument(components, events)
    events("run_start", topic=topic, mode=mode)
    if resume_fallback:
        events("agent_detail", agent="framing", detail=f"Reprise impossible ({resume_fallback}) : analyse complète")
    try:
        run_slr(SLRConfig(topic=topic, workdir=workdir, on_event=events, **kwargs), components)
    except BaseException as exc:  # noqa: BLE001 - tracé dans le journal puis remonté à l'interface
        events("run_error", error_type=type(exc).__name__, message=str(exc)[:500])
        raise
    cache = getattr(components.model, "cache", None)
    meta = {
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - started, 1),
        "parent": parent,
        "reason": reason,  # "quota" : reprise avec une autre clé après un quota épuisé ; sinon décisions humaines
        "resume_from": resume_from,
        "resume_fallback": resume_fallback,
        "options": {
            "include_terms": include_terms, "exclude_terms": exclude_terms, "llm_screening": llm_screening,
            "llm_planner": llm_planner, "llm_judge": llm_judge, "derive_concepts": derive_concepts, "use_cache": use_cache,
        },
        "human_decisions": {k: list(v) for k, v in human.items()},
        "evidence_decisions": evidence_decisions or [],
        "cache": {"hits": cache.hits, "misses": cache.misses, "summary": cache.summary()} if cache else None,
    }
    (workdir / "artifacts" / "ui_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return workdir


class BackgroundRun:
    """Exécute une fonction dans un thread (l'interface sonde l'avancement sans se bloquer)."""

    def __init__(self, fn, **kwargs):
        self.result = None
        self.error: BaseException | None = None
        self._started = time.time()
        self._thread = threading.Thread(target=self._target, args=(fn, kwargs), daemon=True)
        self._thread.start()

    def _target(self, fn, kwargs):
        try:
            self.result = fn(**kwargs)
        except BaseException as exc:  # noqa: BLE001 - l'erreur est remontée à l'interface
            self.error = exc

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()

    @property
    def elapsed(self) -> float:
        return time.time() - self._started


def instrument(components, events: EventLog) -> None:
    """Branche le suivi en direct sur les composants : appels aux bases, lecture des documents, extractions, appels LLM."""
    registry = components.registry

    def wrap_search(name: str, search):
        def run(query: str, limit: int):
            label = SOURCE_LABELS.get(name, name)
            events("tool", tool=label, query=query[:160], status="start")
            try:
                results = search(query, limit)
            except Exception as exc:  # noqa: BLE001 - l'erreur est tracée puis remontée telle quelle
                events("tool", tool=label, status="error", message=str(exc)[:160])
                raise
            events("tool", tool=label, status="done", n=len(results))
            return results

        return run

    components.registry = ToolRegistry([SearchTool(n, wrap_search(n, registry.authorize(n).search)) for n in registry.names])

    fetcher = components.fetcher

    def fetch(paper):
        events("fetch", title=str(getattr(paper, "title", ""))[:110], status="start")
        pages = fetcher(paper)
        events("fetch", title=str(getattr(paper, "title", ""))[:110], status="done" if pages else "missing")
        return pages

    components.fetcher = fetch

    extractor = components.extractor

    def extract(question, context):
        events("extract", question=str(question)[:130])
        return extractor(question, context)

    components.extractor = extract
    for model in {id(m): m for m in (components.model, components.screening_model, components.query_model) if m is not None}.values():
        if hasattr(model, "on_call"):
            model.on_call = lambda: events("llm")


def events_path(workdir: Path) -> Path:
    return Path(workdir) / "events.jsonl"


def load_events(workdir: Path) -> list[dict]:
    return read_events(events_path(workdir))


# ---------------------------------------------------------------------------
# Contrôles préalables (mode live) et export
# ---------------------------------------------------------------------------


@dataclass
class Check:
    name: str
    ok: bool
    hint: str = ""


def live_readiness(settings: Settings | None = None, timeout: float = 4.0) -> list[Check]:
    """Vérifie, AVANT une analyse de plusieurs minutes, que la clé Groq est présente, acceptée et que le modèle est disponible."""
    import httpx

    s = settings or Settings()
    if not s.groq_api_key:
        return [Check("Clé API Groq", False, "Renseignez votre clé Groq pour lancer une analyse.")]
    try:
        response = httpx.get(
            "https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {s.groq_api_key}"}, timeout=timeout,
        )
    except Exception:  # noqa: BLE001 - hors ligne, DNS, délai dépassé : même diagnostic
        return [Check("Clé API Groq", True), Check("Connexion à Groq", False, "Groq est injoignable : vérifiez votre connexion internet.")]
    if response.status_code in (401, 403):
        return [Check("Clé API Groq", False, "Clé refusée par Groq : vérifiez qu'elle est correcte et active.")]
    checks = [Check("Clé API Groq", True), Check("Connexion à Groq", response.status_code < 500, "Groq renvoie une erreur : réessayez dans un instant.")]
    if response.status_code == 200:
        try:
            available = {m.get("id") for m in response.json().get("data", [])}
        except ValueError:
            available = set()
        if available:
            checks.append(Check(f"Modèle {s.groq_model}", s.groq_model in available, "Ce modèle n'est pas disponible pour votre compte : changez GROQ_MODEL."))
    return checks


def zip_run(path: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(Path(path).rglob("*")):
            if file.is_file():
                archive.write(file, file.relative_to(path).as_posix())
    return buffer.getvalue()


def rag_self_evaluation() -> dict:
    """Auto-évaluation du RAG sur toutes les décisions humaines mémorisées (toutes analyses confondues)."""
    return feedback_metrics(feedback_store(runs_root() / "rag_feedback.jsonl").all())
