# SLRResearchAI — chaîne complète TD01 → TD07

Ce dépôt est le **TD07 du prof comme base cumulative**. Son code n'est pas modifié :
on ajoute un orchestrateur qui enchaîne les étapes en s'appuyant sur ses fonctions.

```text
sujet
 └─ TD01-02  few-shot → regex/Pydantic → 1 repair → questions + requêtes   (search_plan.py)
     └─ TD03  ReAct contrôlé + outils → SearchState → SearchArtifact        (react_agent.py)
         └─ TD04  A règles + B LLM + C comparaison + arbitre humain         (screening_agent.py, llm_screening_agent.py)
             └─ documents  PDF open access → pages extraites                (pdf_loader.py)
                 └─ TD05-06  RAG agentique par (RQ, étude) → preuves vérifiées (agentic_rag.py, rag_pipeline.py)
                     └─ TD07  plan → validation → exécution → replanning    (plan_and_execute.py)
                         └─ rapport SLR : flux PRISMA simplifié, preuves, synthèse, limites
```

## Lancer

```bash
python -m pytest -q                       # 89 tests : 67 des TD, 18 de la chaîne, 4 du repli JSON
python run_slr.py --offline               # rejoue les artefacts du cours, aucun LLM/réseau
python run_slr.py --live --topic "Mon sujet" --interactive   # LLM + API + PDF réels (.env)
```

Sorties dans `runs/latest/` : `slr_report.md` + `artifacts/*.json` (un artefact par étape).

## Ce qui a été ajouté (nouveaux fichiers uniquement)

| Fichier | Rôle |
|---|---|
| `slrresearch/pipeline/slr_pipeline.py` | étapes, adaptateurs de handoff, rapport |
| `slrresearch/pipeline/slr_components.py` | composants `live` (Groq/Ollama, API, PDF) et `offline` (déterministes) |
| `run_slr.py` | ligne de commande |
| `tests/pipeline/test_slr_pipeline.py` | tests des handoffs et de la chaîne |

Seul fichier du prof modifié : `plan_and_execute.py`, uniquement aux emplacements `TODO` du TD07.

## Les « trous » de liaison comblés

1. **TD02 → TD03** : le TD02 produit les clés `scholar/ieee/acm`, le TD03 attend `openalex/crossref/semantic_scholar` → `ENGINE_MAP`.
2. **Requêtes fixées sur un seul sujet** : `SEARCH_CONCEPTS` est codé en dur ; en live, les concepts sont dérivés du sujet (`--course-queries` pour garder ceux du TD02).
3. **TD03 → TD04** : `state_to_artifact()` (SearchState terminé → SearchArtifact), erreurs d'API comme le `429` conservées.
4. **TD04 → TD05** : décisions → `screening_decisions.json` ; un cas sans arbitre reste *en attente* et **n'entre pas** dans la synthèse.
5. **PDF → manifeste** : statuts `downloaded / manual_required / unavailable`.
6. **TD05-06 → TD07** : preuves vérifiées → `EvidenceItem` (les facettes couvertes alimentent le replanning).

## Limites à connaître

- Le mode `offline` n'utilise **aucun LLM** : questions, extraction et planification sont déterministes. Il prouve la chaîne, pas la qualité scientifique.
- Le mode `live` n'a pas pu être exécuté ici (pas de réseau ni de clé) : à tester chez toi, d'abord sur un petit sujet.
- Les critères `include/exclude` du screening A sont ceux du cours : adapte `--include-terms` / `--exclude-terms` à ton sujet.
- Les facettes par défaut (offline) sont génériques et anglophones ; en live le LLM les propose par question.
- Le résultat n'est **pas une SLR publiable** : un seul évaluateur plus un LLM, pas de risque de biais, recherche non exhaustive.
