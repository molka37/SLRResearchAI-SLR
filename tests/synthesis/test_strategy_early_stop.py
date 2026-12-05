"""Synthèse : les stratégies qui ne peuvent plus être retenues ne sont pas générées (même plan exécuté)."""

from slrresearch.pipeline.slr_pipeline import limitation_replanner, make_rule_based_planner, synthesis_stage
from slrresearch.synthesis.planning_models import EvidenceItem


def item(i, rq, facets):
    return EvidenceItem(id=f"E{i}", rq_id=rq, paper_id=f"P{i}", research_question=f"{rq} ?", paper_title="t",
                        finding=f"Constat {i} vérifié dans la source.", text=f"Constat {i} vérifié dans la source.",
                        year=2024, source="fulltext", facets=facets, page=1)


EVIDENCE = [item(1, "RQ1", ["a"]), item(2, "RQ1", ["b"]), item(3, "RQ2", ["a"]), item(4, "RQ3", ["c"])]


def counting(planner, spoil_direct=False):
    calls = []

    def plan(strategy, objective, evidence):
        calls.append(strategy)
        result = planner(strategy, objective, evidence)
        if spoil_direct and strategy == "direct":  # étape sans objectif : complétude < 1, plan encore valide
            result = result.model_copy(update={"steps": [s.model_copy(update={"objective": ""}) for s in result.steps]})
        return result

    return plan, calls


def run(compare_all, spoil_direct=False):
    planner, calls = counting(make_rule_based_planner({}), spoil_direct)
    return synthesis_stage(EVIDENCE, planner, limitation_replanner, "Produire une note.", compare_all=compare_all), calls


def test_plan_direct_optimal_les_autres_ne_sont_pas_generes():
    full, all_calls = run(compare_all=True)
    lazy, lazy_calls = run(compare_all=False)
    assert all_calls == ["direct", "cot", "tot"] and lazy_calls == ["direct"]
    assert lazy.skipped_strategies == ["cot", "tot"] and full.skipped_strategies == []
    assert lazy.chosen_strategy == full.chosen_strategy == "direct"
    assert lazy.adaptive == full.adaptive and lazy.classic == full.classic


def test_plan_direct_sous_optimal_la_comparaison_continue():
    full, _ = run(compare_all=True, spoil_direct=True)
    lazy, lazy_calls = run(compare_all=False, spoil_direct=True)
    assert lazy_calls == ["direct", "cot"] and lazy.skipped_strategies == ["tot"]
    assert lazy.chosen_strategy == full.chosen_strategy == "cot"
    assert lazy.adaptive == full.adaptive


def test_live_ne_compare_plus_par_defaut():
    import inspect

    from slrresearch.pipeline.slr_components import build_live_components
    from slrresearch.pipeline.slr_pipeline import SLRComponents

    assert inspect.signature(build_live_components).parameters["compare_strategies"].default is False
    assert SLRComponents.__dataclass_fields__["compare_strategies"].default is True  # hors ligne : TD07 inchangé
