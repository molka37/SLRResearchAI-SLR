# SLRResearchAI — chaîne complète TD01 → TD08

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
                         └─ TD08  QualityAgent + superviseur : ACCEPT / REVISE → rag|writing / ESCALATE (quality/)
                             └─ rapport SLR : flux PRISMA simplifié, preuves, synthèse, contrôle qualité, limites
```

## Lancer

```bash
python -m pytest -q                       # aucun appel LLM ni réseau
python run_slr.py --offline               # rejoue les artefacts du cours, aucun LLM/réseau
python run_slr.py --live --topic "Mon sujet" --interactive   # LLM + API + PDF réels (.env)
```

Sorties dans `runs/latest/` : `slr_report.md` + `artifacts/*.json` (un artefact par étape).

## Ce qui a été ajouté (nouveaux fichiers uniquement)

| Fichier | Rôle |
|---|---|
| `slrresearch/pipeline/slr_pipeline.py` | étapes, adaptateurs de handoff, rapport |
| `slrresearch/pipeline/slr_components.py` | composants `live` (Groq, API, PDF, embeddings locaux) et `offline` (déterministes) |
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
7. **TD07 → TD08** (`pipeline/slr_quality.py`) : la synthèse devient `synthesis_note.json`
   (`sections` par RQ + une `claim` par preuve, avec la citation exacte pour le juge). Le superviseur
   `full_supervisor_run` rejoue Search → Screening → RAG → Writing → Quality avec les artefacts réels,
   puis route la réparation selon `repair_target` :
   - RQ sans section → `quality→writing→quality` : le Writer ajoute une section « aucune preuve » ;
   - affirmation non soutenue → `quality→rag→writing→quality` : le RAG retransmet les preuves (il n'est
     pas relancé), le Writer retire l'affirmation.
   En live, le juge LLM (`build_llm_judge`) complète les règles ; `--no-llm-judge` le désactive.
   Le contrat `EvidenceItem` a été déplacé dans `core/evidence.py` (réexporté par `planning_models.py`)
   pour que `quality/` ne dépende pas de `synthesis/`.

### TD07 : stratégies de plan générées seulement si elles peuvent être retenues (05/12/2026)

La sélection du TD07 garde la **première** stratégie au meilleur triplet (couverture des RQ, cohérence,
complétude). Un plan valide de la chaîne atteint presque toujours (1, 1, 1) : `direct` est alors retenu et les
plans CoT (2 appels LLM) et ToT (3 appels) ne servent qu'à une phrase du rapport. Dans tous les runs enregistrés,
la stratégie retenue est `direct`.

En live, `compare_until_optimal` (`pipeline/stages/synthesis.py`, le fichier du prof n'est pas modifié) arrête
la comparaison dès qu'un plan est optimal. Le plan exécuté et les sections sont strictement les mêmes ; seules les
stratégies qui ne pouvaient plus gagner ne sont pas générées. Si `direct` n'est pas optimal, CoT puis ToT sont
générés comme avant. Le rapport le signale (« cot, tot non générés, ils ne pouvaient pas être retenus »).
`--compare-strategies` rétablit la comparaison complète ; le mode hors ligne la garde.

Mesures :
- Sur les 45 preuves du run `20261205-155505-live`, l'exécution est identique (plan, sections, révisions,
  exécution classique) : 1 plan généré au lieu de 3. C'est vrai aussi avec un plan LLM simulé (1 appel au lieu
  de 6) et quand `direct` est sous-optimal (3 appels au lieu de 6, CoT retenu dans les deux versions ;
  `tests/synthesis/test_strategy_early_stop.py`).
- Temps : dans ce run, la synthèse a duré 205 s, dont 151 s pour CoT et ToT. Avec les 429 de Groq juste après
  l'étape preuves, ces deux plans ont été rejetés et remplacés par le plan à règles. La synthèse se limite
  désormais à l'appel `direct` (53 s dans ce run). C'est une estimation à partir des horodatages
  d'`events.jsonl`, pas une mesure sur un nouveau run live.

### TD08 : contrôles ajoutés dans la chaîne

`evaluate_rules` (code du TD) compare l'affirmation au champ `finding` de la preuve ; dans la chaîne,
l'affirmation *est* ce `finding`, donc ce contrôle passe toujours. `slr_quality.py` ajoute deux
contrôles qui comparent l'affirmation à la **citation exacte** de l'article :

- **chiffres** (sans LLM) : chaque nombre de l'affirmation doit figurer dans la citation
  (« 99,6 % » ↔ « 99.6% ») ;
- **pertinence** (LLM, un appel pour toutes les affirmations) : la citation répond-elle à la RQ ?
  (ni contexte général, ni travail d'autres auteurs, ni sujet voisin).

Une affirmation signalée part en `quality→rag→writing→quality` : le Writer la retire, et la section
« Synthèse » du rapport affiche la version validée.

### Résumé quand le PDF est bloqué

Une étude retenue sans texte intégral (éditeur qui bloque les scripts) est exploitée via son résumé
(≥ 40 mots), sauf si c'est la même étude qu'un texte intégral déjà obtenu (titres proches).
Ses preuves sont marquées « résumé » dans le rapport.

### TD08 : budget du superviseur

Le chemin A5 complet compte 8 actions (4 handoffs initiaux, l'évaluation Quality, puis
`quality→rag`, `rag→writing`, `writing→quality`) et consomme 7 unités de budget. Avec les valeurs par
défaut de `full_supervisor_run` (`max_handoffs=7`) et de `build_state` (`budget=6`), il s'arrête avant le
second passage par Quality. La chaîne utilise `max_handoffs=11` et `budget=10`.

## Mise à jour : requêtes par question de recherche (live)

Les points 1 et 2 ci-dessus décrivent la méthode historique, qui reste le **repli**. En live, la méthode par défaut
est `protocol/query_planning/` : décomposition des RQ (un appel LLM) → requêtes construites et validées en Python.
`planned_searches` lance la requête principale sur les trois moteurs, puis une requête `focused` par RQ sur OpenAlex.
`plan_screening_terms` fournit au screening A les termes de la requête principale ; `derive_concepts` n'est appelé
que si le plan échoue. Voir [AMELIORATION_REQUETES.md](AMELIORATION_REQUETES.md).

## Limites à connaître

- Le mode `offline` n'utilise **aucun LLM** : questions, extraction et planification sont déterministes. Il prouve la chaîne, pas la qualité scientifique.
- Le mode `live` n'a pas pu être exécuté ici (pas de réseau ni de clé) : à tester chez toi, d'abord sur un petit sujet.
- Les critères `include/exclude` du screening A sont ceux du cours : adapte `--include-terms` / `--exclude-terms` à ton sujet.
- Les facettes par défaut (offline) sont génériques et anglophones ; en live le LLM les propose par question.
- Le résultat n'est **pas une SLR publiable** : un seul évaluateur plus un LLM, pas de risque de biais, recherche non exhaustive.
