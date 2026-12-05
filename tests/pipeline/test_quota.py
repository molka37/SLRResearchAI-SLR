"""Quota LLM du jour épuisé : arrêt propre du run, puis reprise avec une autre clé là où il s'est arrêté."""

import json
from pathlib import Path

from slrresearch.core.retry import QuotaExhausted
from slrresearch.pipeline.slr_components import build_offline_components
from slrresearch.pipeline.slr_pipeline import QUOTA_HALT, SLRConfig, run_slr

ROOT = Path(__file__).parents[2]
TOPIC = "Utilisation des LLM pour assister le screening des SLR"
MESSAGE = "Rate limit reached on tokens per day (TPD): Limit 200000"


def components(**overrides):
    c = build_offline_components(ROOT / "data" / "course_artifacts")
    for key, value in overrides.items():
        setattr(c, key, value)
    return c


def exhausted(*args, **kwargs):
    raise QuotaExhausted(MESSAGE)


def run(workdir, comps, **config):
    return run_slr(SLRConfig(topic=TOPIC, workdir=workdir, **config), comps)


def test_quota_pendant_les_preuves_arrete_proprement_puis_reprend_aux_preuves(tmp_path):
    events = []
    halted = run(tmp_path, components(extractor=exhausted), on_event=lambda kind, **d: events.append((kind, d)))
    assert halted.status == "halted" and halted.halted_at == QUOTA_HALT
    assert halted.quota == {"stage": "evidence", "resume_from": "evidence", "message": MESSAGE}
    assert ("quota_exhausted", {"stage": "evidence", "resume_from": "evidence", "message": MESSAGE}) in events
    saved = json.loads((tmp_path / "artifacts" / "slr_run.json").read_text(encoding="utf-8"))
    assert saved["quota"]["resume_from"] == "evidence" and saved["halted_at"] == QUOTA_HALT
    assert (tmp_path / "slr_report.md").exists()  # rapport partiel écrit, rien de corrompu

    # Nouvelle clé : reprise sur place aux preuves, l'amont (corpus, sélection, documents) est rechargé.
    resumed = run(tmp_path, components(), resume_from="evidence")
    reference = run(tmp_path / "reference", components())
    assert resumed.status == "completed" and resumed.quota is None
    assert resumed.flow == reference.flow


def test_quota_pendant_le_controle_qualite_reprend_aux_preuves(tmp_path):
    halted = run(tmp_path, components(quality_judge=exhausted))
    assert halted.halted_at == QUOTA_HALT
    assert halted.quota["stage"] == "synthesis" and halted.quota["resume_from"] == "evidence"
