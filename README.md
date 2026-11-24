# SLRResearchAI — revue systématique assistée par agents LLM

Chaîne complète **TD01 → TD08** : sujet → questions/requêtes → recherche (agent ReAct)
→ screening (règles + LLM + humain) → PDF → RAG agentique → plan-and-execute → contrôle qualité
multi-agent (QualityAgent + superviseur) → rapport SLR.

## Démarrage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # puis renseigner GROQ_API_KEY si provider=groq

pytest -q                                              # 179 tests
python run_slr.py --offline                            # rejoue les artefacts du cours (sans LLM/réseau)
python run_slr.py --live --topic "Mon sujet" --interactive   # LLM + API + PDF réels
```

Sorties : `runs/latest/slr_report.md` + `runs/latest/artifacts/*.json` (un artefact par étape)
+ `runs/latest/exports/` (références BibTeX/RIS/CSV) + `runs/latest/prisma_flow.svg` (diagramme PRISMA 2020).

## Architecture

Un sous-paquet par étape du pipeline. **Les paquets « métier » ne dépendent pas les uns des autres** ;
seul `pipeline/` les connaît tous et fait les adaptateurs de handoff.

```text
.
├── run_slr.py                  # CLI principale (--offline / --live)
│
├── slrresearch/
│   ├── core/                   # configuration, fabrique LLM / embeddings, contrat EvidenceItem
│   │   └── config.py  llm.py  evidence.py  retry.py  cache.py
│   ├── reporting/              # livrables : exports de références, diagramme PRISMA, kappa de Cohen
│   │   └── references.py  prisma.py  agreement.py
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

## Exports de références, PRISMA et accord inter-évaluateurs

- `reporting/references.py` : exporte les articles en **BibTeX**, **RIS** et **CSV** dans `runs/latest/exports/`
  (`references_all.*` = tous les articles trouvés ; `references_included.*` = retenus au screening). Le CSV contient la
  décision de screening, qui l'a prise et pourquoi. DOI normalisés (minuscules, sans `https://doi.org/`), clés BibTeX
  uniques, caractères spéciaux échappés. Le rapport donne un diagnostic (DOI, résumés, doublons de DOI restants).
  Le type de publication réel n'étant pas fourni par les API, les entrées BibTeX sont de type `@misc` (RIS : `GEN`).
- `reporting/prisma.py` : diagramme de flux **PRISMA 2020** en SVG (`prisma_flow.svg`), généré à partir des nombres du
  flux du pipeline et référencé dans le rapport. Une boîte dont le nombre est inconnu est omise, jamais inventée.
- `reporting/agreement.py` : **kappa de Cohen** entre le screening A (règles) et B (LLM), ajouté à `screening.stats`
  (`ab_kappa`, `ab_kappa_n`) et au rapport, avec l'interprétation de Landis & Koch. `None` si non défini (une seule
  catégorie, échantillon vide). Attention : A et B ne sont pas deux évaluateurs humains indépendants.

## Limites

Le mode offline prouve la chaîne, pas la qualité scientifique. Le mode live doit être testé
d'abord sur un petit sujet. Résultat non publiable (un évaluateur + un LLM, pas d'évaluation
du risque de biais, recherche non exhaustive).
