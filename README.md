# SLRResearchAI — revue systématique assistée par agents LLM

Chaîne complète **TD01 → TD08** : sujet → questions/requêtes → recherche (agent ReAct)
→ screening (règles + LLM + humain) → PDF → RAG agentique → plan-and-execute → contrôle qualité
multi-agent (QualityAgent + superviseur) → rapport SLR.

## Démarrage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # puis renseigner GROQ_API_KEY si provider=groq

pytest -q                                              # 159 tests
python run_slr.py --offline                            # rejoue les artefacts du cours (sans LLM/réseau)
python run_slr.py --live --topic "Mon sujet" --interactive   # LLM + API + PDF réels
```

Sorties : `runs/latest/slr_report.md` + `runs/latest/artifacts/*.json` (un artefact par étape).

## Architecture

Un sous-paquet par étape du pipeline. **Les paquets « métier » ne dépendent pas les uns des autres** ;
seul `pipeline/` les connaît tous et fait les adaptateurs de handoff.

```text
.
├── run_slr.py                  # CLI principale (--offline / --live)
│
├── slrresearch/
│   ├── core/                   # configuration, fabrique LLM / embeddings, contrat EvidenceItem
│   │   └── config.py  llm.py  evidence.py
│   ├── protocol/               # TD01-02 — questions de recherche + plan de recherche
│   │   ├── research_questions.py   search_plan.py   handoff.py
│   ├── search/                 # TD03 — agent ReAct contrôlé + outils bibliographiques
│   │   ├── contracts.py   tools.py   real_tools.py   runtime.py
│   │   ├── policies.py    react_agent.py   workflow.py   demo.py
│   ├── screening/              # TD04 — règles (A) + LLM (B) + comparaison + arbitre humain
│   │   ├── artifacts.py   screening_agent.py   llm_screening_agent.py
│   ├── documents/              # PDF open access → pages extraites
│   │   └── pdf_loader.py
│   ├── rag/                    # TD05-06 — RAG simple puis agentique, preuves vérifiées
│   │   ├── rag_models.py  rag_pipeline.py  rag_artifacts.py
│   │   └── agentic_rag.py  agentic_rag_models.py  agentic_rag_runtime.py  agentic_rag_artifacts.py
│   ├── synthesis/              # TD07 — plan → validation → exécution → replanning
│   │   └── planning_models.py  plan_and_execute.py  td07_runtime.py
│   ├── quality/                # TD08 — QualityAgent, juge LLM, handoffs, pipeline fixe / superviseur
│   │   └── quality_models.py  quality_agent.py  orchestrator.py  td08_runtime.py
│   └── pipeline/               # orchestrateur : enchaîne tout, produit le rapport
│       ├── slr_pipeline.py     # étapes, handoffs, rapport
│       ├── slr_quality.py      # adaptateur TD07 → TD08 (artefact d'écriture, Writer de réparation)
│       └── slr_components.py   # composants live (LLM/API/PDF) et offline (déterministes)
│
├── data/course_artifacts/      # artefacts du cours (entrées du mode offline et des tests)
├── docs/PIPELINE.md            # détail des handoffs TD à TD
├── tests/                      # miroir de slrresearch/ : core, protocol, search, screening, rag, synthesis, pipeline
└── runs/                       # sorties générées (ignoré par git)
```

### Sens des dépendances

```text
run_slr.py
          │
          ▼
     pipeline  ───────────►  core
          │
          ├──► protocol   (indépendants entre eux)
          ├──► search
          ├──► screening
          ├──► documents
          ├──► rag
          ├──► synthesis
          └──► quality
```

Règle : un paquet métier n'importe jamais `pipeline/` ni un autre paquet métier.
Pour ajouter une étape, créer un sous-paquet et la brancher dans `pipeline/slr_pipeline.py`.

## Fiabilité et performance LLM

- `core/retry.py` : nouvelles tentatives avec backoff exponentiel + jitter sur 429 / 5xx / timeouts
  (en-tête `Retry-After` respecté). Appliqué à tous les appels du modèle via `JsonFallbackModel`.
- Screening LLM exécuté en parallèle (`screening_stage(..., max_workers=4)`) ; l'arbitrage humain
  reste séquentiel. Mettre `max_workers=1` pour revenir au mode séquentiel.

## Cache des appels LLM

- `core/cache.py` : cache disque (`.cache/llm/`, ignoré par git) des réponses LLM, clé = modèle + schéma + prompt exact.
  Seules les réponses réussies sont stockées ; un relancement après un plantage ne repaie pas les appels déjà faits.
- Actif par défaut en `--live` ; `--no-cache` le désactive, `--cache-dir` change le dossier.
  Supprimer `.cache/llm/` pour repartir de zéro. Le bilan « Cache LLM : N relues, M appels » s'affiche en fin de run.

## Limites

Le mode offline prouve la chaîne, pas la qualité scientifique. Le mode live doit être testé
d'abord sur un petit sujet. Résultat non publiable (un évaluateur + un LLM, pas d'évaluation
du risque de biais, recherche non exhaustive).
