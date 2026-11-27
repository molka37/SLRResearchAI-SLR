"""Exécution ISOLÉE du plan de requêtes : sujet + RQ -> (1 appel LLM au plus) -> query_plan + rapport.

N'importe ni le pipeline, ni les clients d'API de recherche, ni le screening/RAG. Trois sources de
décomposition : `mock` (réponse packagée), `saved` (réponse LLM sauvegardée) — zéro appel réseau —
et `live` (un appel Groq contrôlé, réponse sauvegardée aussitôt pour ne jamais la repayer).
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from pydantic import BaseModel

from slrresearch.protocol.query_planning.boolean import parse_boolean, normalize
from slrresearch.protocol.query_planning.decomposition import CallBudgetExceeded, Decomposition, QueryPlanningError
from slrresearch.protocol.query_planning.legacy import to_legacy_queries
from slrresearch.protocol.query_planning.models import ConceptRole, QueryPlan
from slrresearch.protocol.query_planning.planner import build_query_plan

Mode = Literal["mock", "saved", "live"]
DEFAULT_TOPIC = "Impact of Generative AI on Industrial Predictive Maintenance"
MOCK_FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "protocol" / "fixtures" / "pdm_decomposition.json"
DEFAULT_MAX_LIVE_CALLS = 2  # 1 appel structuré + au plus 1 repli JSON (comportement de decompose_research_questions)


# --- modèles « zéro appel » ---------------------------------------------------


class SavedResponseModel:
    """Rejoue une décomposition déjà obtenue (fixture ou réponse live sauvegardée). Aucun accès réseau."""

    def __init__(self, payload: dict):
        self.payload = payload
        self.calls = 0  # appels LLM réels : toujours 0

    def with_structured_output(self, schema):
        outer = self

        class _Structured:
            def invoke(self, prompt, *args, **kwargs):
                return schema.model_validate(outer.payload)

        return _Structured()

    def invoke(self, prompt, *args, **kwargs):
        return SimpleNamespace(content=json.dumps(self.payload))


# --- modèle live mesuré -------------------------------------------------------


@dataclass
class LLMUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    reports_usage: bool = False  # vrai seulement si le fournisseur a renvoyé usage_metadata

    def add(self, message: Any) -> None:
        meta = getattr(message, "usage_metadata", None)
        if meta:
            self.reports_usage = True
            self.input_tokens += int(meta.get("input_tokens", 0))
            self.output_tokens += int(meta.get("output_tokens", 0))
            self.total_tokens += int(meta.get("total_tokens", 0))


def _json_from_text(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Aucun objet JSON dans la réponse du modèle")
    return json.loads(text[start : end + 1])


@dataclass
class MeteredModel:
    """Enrobe le vrai modèle de chat : compte chaque requête envoyée, relève l'usage de jetons s'il existe,
    capture la réponse brute et refuse de dépasser `max_calls`."""

    model: Any
    max_calls: int = DEFAULT_MAX_LIVE_CALLS
    usage: LLMUsage = field(default_factory=LLMUsage)
    captured: dict | None = None
    raw_text: str | None = None  # dernière réponse texte brute, pour diagnostiquer un JSON invalide
    finish_reason: str | None = None  # « length » = réponse coupée par le budget de sortie

    def _spend(self) -> None:
        if self.usage.calls >= self.max_calls:
            raise CallBudgetExceeded(f"Plafond de {self.max_calls} appel(s) LLM atteint")
        self.usage.calls += 1

    def with_structured_output(self, schema):
        outer = self

        class _Structured:
            def invoke(self, prompt, *args, **kwargs):
                outer._spend()
                result = outer.model.with_structured_output(schema, include_raw=True).invoke(prompt)
                outer.usage.add(result.get("raw"))
                if result.get("parsing_error") is not None or result.get("parsed") is None:
                    raise ValueError(f"Sortie structurée invalide : {result.get('parsing_error')}")
                parsed = result["parsed"]
                outer.captured = parsed.model_dump(mode="json") if isinstance(parsed, BaseModel) else dict(parsed)
                return parsed

        return _Structured()

    def invoke(self, prompt, *args, **kwargs):
        self._spend()
        response = self.model.invoke(prompt)
        self.usage.add(response)
        self.raw_text = str(response.content)
        self.finish_reason = (getattr(response, "response_metadata", None) or {}).get("finish_reason")
        try:
            self.captured = _json_from_text(str(response.content))
        except ValueError:
            pass
        return response


def build_live_model(max_calls: int = DEFAULT_MAX_LIVE_CALLS) -> MeteredModel:
    """Vrai modèle Groq via la configuration du projet ; `max_retries=0` : une requête échouée n'est jamais
    rejouée en silence par le client (sinon le compteur d'appels sous-estimerait le quota consommé)."""
    from slrresearch.core.config import Settings, build_model, tune_for_planning

    settings = Settings()
    raw = tune_for_planning(build_model(settings), settings.groq_model)
    if hasattr(raw, "max_retries"):
        raw.max_retries = 0
    return MeteredModel(raw, max_calls=max_calls)


# --- exécution ------------------------------------------------------------------


@dataclass
class IsolatedRun:
    mode: Mode
    topic: str
    questions: list[Any]
    plan: QueryPlan | None
    error: str | None
    usage: LLMUsage
    captured_response: dict | None
    created_at: str


def questions_from_texts(texts: list[str]) -> list[SimpleNamespace]:
    return [SimpleNamespace(identifier=f"RQ{i}", question=t.strip()) for i, t in enumerate(texts, 1)]


def load_decomposition(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    Decomposition.model_validate(payload)  # échoue tôt si le fichier n'est pas une décomposition
    return payload


def run_isolated(topic: str, questions: list[Any], model: Any, mode: Mode, save_response: Path | None = None) -> IsolatedRun:
    """Un seul `build_query_plan` : décomposition (LLM ou rejeu), puis tout le reste en Python déterministe."""
    plan, error = None, None
    try:
        plan = build_query_plan(model, topic, questions)
    except (QueryPlanningError, CallBudgetExceeded, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    usage = getattr(model, "usage", None) or LLMUsage()
    raw_text = getattr(model, "raw_text", None)
    if save_response is not None and error and raw_text is not None:
        save_response.parent.mkdir(parents=True, exist_ok=True)
        save_response.with_name("llm_raw.txt").write_text(
            f"finish_reason={getattr(model, 'finish_reason', None)}\n{raw_text}", encoding="utf-8")
    captured = getattr(model, "captured", None)
    if save_response is not None and captured is not None:  # sauvegardé même si la validation a échoué
        save_response.parent.mkdir(parents=True, exist_ok=True)
        save_response.write_text(json.dumps(captured, ensure_ascii=False, indent=2), encoding="utf-8")
    return IsolatedRun(mode, topic, questions, plan, error, usage, captured, datetime.now(timezone.utc).isoformat(timespec="seconds"))


# --- sorties ---------------------------------------------------------------------


def redundancy_table(plan: QueryPlan) -> list[dict]:
    """Jaccard sur les termes pour chaque paire de requêtes d'une même RQ et d'une même langue."""
    rows = []
    for rq in plan.rq_plans:
        for a, b in itertools.combinations([q for q in rq.queries], 2):
            if a.language != b.language:
                continue
            ta = {normalize(t) for t in parse_boolean(a.boolean_query)}
            tb = {normalize(t) for t in parse_boolean(b.boolean_query)}
            rows.append({"rq_id": rq.rq_id, "a": a.query_id, "b": b.query_id, "jaccard": round(len(ta & tb) / len(ta | tb), 2)})
    return rows


def run_to_dict(run: IsolatedRun) -> dict:
    """Sortie JSON structurée, stable pour comparer deux exécutions (seul `created_at` varie)."""
    usage = run.usage
    return {
        "run": {
            "mode": run.mode, "created_at": run.created_at, "status": "failed" if run.error else "ok", "error": run.error,
            "llm": {
                "calls": usage.calls,
                "token_usage_available": usage.reports_usage,
                "input_tokens": usage.input_tokens if usage.reports_usage else None,
                "output_tokens": usage.output_tokens if usage.reports_usage else None,
                "total_tokens": usage.total_tokens if usage.reports_usage else None,
            },
        },
        "topic": run.topic,
        "questions": [{"identifier": q.identifier, "question": q.question} for q in run.questions],
        "query_plan": run.plan.model_dump(mode="json") if run.plan else None,
        "legacy_queries": to_legacy_queries(run.plan) if run.plan else None,
        "redundancy": redundancy_table(run.plan) if run.plan else [],
    }


def _terms_by_role(rq) -> dict[str, list[str]]:
    out = {r.value: [] for r in ConceptRole}
    for c in rq.concepts:
        out[c.role.value] += c.terms + c.specialized_terms
    return out


def render_report(run: IsolatedRun) -> str:
    usage = run.usage
    lines = ["# Query-planning report (isolated run)", "", f"- **Mode:** {run.mode}", f"- **Created:** {run.created_at}",
             f"- **Status:** {'FAILED — ' + run.error if run.error else 'ok'}", "", "## Topic", "", run.topic, "", "## Research questions", ""]
    lines += [f"- **{q.identifier}** — {q.question}" for q in run.questions]
    lines += ["", "## LLM usage", "", f"- **Groq/LLM API calls: {usage.calls}**"
              + (" (mock/saved responses: no network)" if run.mode != "live" else "")]
    if usage.reports_usage:
        lines.append(f"- Tokens (as reported by the provider): input {usage.input_tokens}, output {usage.output_tokens}, total {usage.total_tokens}")
    else:
        lines.append("- Token consumption: not available" + (" (no LLM call made)" if usage.calls == 0 else " (provider returned no usage data)"))
    plan = run.plan
    if plan is None:
        return "\n".join(lines + ["", "No query plan was produced; see the error above. A captured LLM response (if any) was still saved."]) + "\n"

    lines += ["", "## Extracted concepts per RQ"]
    for rq in plan.rq_plans:
        lines += ["", f"### {rq.rq_id} — {rq.question}", "", "| Concept | Facet | Role | General terms | Specialised terms | French terms |", "|---|---|---|---|---|---|"]
        for c in rq.concepts:
            lines.append(f"| {c.label} | {c.facet.value} | {c.role.value} | {'; '.join(c.terms)} | {'; '.join(c.specialized_terms) or '—'} | {'; '.join(c.french_terms) or '—'} |")
        roles = _terms_by_role(rq)
        lines += [""] + [f"- **{role} terms:** {'; '.join(terms) or '—'}" for role, terms in roles.items()]

    lines += ["", "## Generated queries by RQ and type"]
    for rq in plan.rq_plans:
        lines += ["", f"### {rq.rq_id}"]
        for q in rq.queries:
            lines += ["", f"**{q.query_id}** — {q.query_type} ({q.language})", f"*Rationale:* {q.rationale}", f"*Coverage:* {q.expected_coverage}",
                      f"*Relaxed concepts:* {', '.join(q.relaxed_concepts) or 'none'}", "", "```", q.boolean_query, "```", f"Keyword form: `{q.keyword_query}`"]
    lines += ["", "## Legacy `queries` field (topic-wide query run on every engine)", ""]
    lines += [f"- **{engine}:** `{query}`" for engine, query in to_legacy_queries(plan).items()]
    lines += [f"- Derivation: {plan.legacy_mapping.strategy}; shared essential concepts: {', '.join(plan.legacy_mapping.shared_essential_concepts)}"]

    errors = [i for i in plan.issues if i.severity == "error"]
    warnings = [i for i in plan.issues if i.severity == "warning"]
    lines += ["", "## Validation", "", f"- All {len(plan.all_queries())} queries passed syntax and essential-concept checks (errors remaining: {len(errors)})"
              if not errors else f"- Errors remaining: {len(errors)}"]
    lines += [f"- Revisions applied: {len(plan.revisions)}"] + [f"  - {r}" for r in plan.revisions]
    lines += [f"- Warnings: {len(warnings)}"] + [f"  - [{i.code}] {i.query_id or i.rq_id or ''} {i.message}" for i in warnings]
    lines += [f"- Errors: {len(errors)}"] + [f"  - [{i.code}] {i.query_id or i.rq_id or ''} {i.message}" for i in errors]

    table = redundancy_table(plan)
    flagged = [r for r in table if any(i.code == "REDUNDANT" and i.query_id == r["b"] for i in plan.issues)]
    lines += ["", "## Redundancy (term overlap, Jaccard, within each RQ)", "",
              f"- Redundant pairs flagged: {len(flagged)}" + "".join(f"\n  - {r['a']} ~ {r['b']}: {r['jaccard']}" for r in flagged),
              f"- Highest overlap: {max((r['jaccard'] for r in table), default=0)}"]
    lines += ["", "| RQ | Query A | Query B | Jaccard |", "|---|---|---|---|"] + [f"| {r['rq_id']} | {r['a']} | {r['b']} | {r['jaccard']} |" for r in table]
    return "\n".join(lines) + "\n"


def write_outputs(run: IsolatedRun, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"json": out_dir / "query_plan.json", "report": out_dir / "report.md"}
    paths["json"].write_text(json.dumps(run_to_dict(run), ensure_ascii=False, indent=2), encoding="utf-8")
    paths["report"].write_text(render_report(run), encoding="utf-8")
    return paths
