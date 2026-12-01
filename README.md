# SLRResearchAI — revue de littérature automatisée par agents

Saisissez un sujet : sept agents spécialisés cherchent la littérature, trient les sources, extraient des
preuves citées mot pour mot, rédigent une synthèse et vérifient chaque affirmation. Vous suivez chaque agent
en direct, puis vous téléchargez le rapport et les références.

## Démarrage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # renseigner GROQ_API_KEY (ou la saisir dans l'interface)
python scripts/hash_password.py   # mot de passe de l'interface → ligne SLR_UI_PASSWORD_HASH=… à coller dans .env
streamlit run app.py
```

Sous Windows (PowerShell), l'environnement s'active avec `.venv\Scripts\Activate.ps1`.

- **LLM : Groq uniquement** (`GROQ_API_KEY`, `GROQ_MODEL`). Aucun service local à démarrer.
- **Embeddings : en mémoire** (`core/embeddings.py`), sans modèle ni service. La recherche de passages est
  lexicale ; chaque preuve est de toute façon vérifiée mot pour mot dans sa source avant d'être acceptée.
- Avant chaque analyse, l'interface vérifie la clé, la connexion à Groq et la disponibilité du modèle.

## Interface

0. **Connexion** : identifiant (`SLR_UI_USER`, défaut `admin`) et mot de passe défini dans `.env`
   (`SLR_UI_PASSWORD_HASH`, ou `SLR_UI_PASSWORD` d'au moins 10 caractères). Aucun mot de passe par défaut ;
   blocage de 5 min après 5 échecs. Détails : [docs/SECURITE.md](docs/SECURITE.md).
1. **Accueil** : un champ pour le sujet, un bouton, les sept agents présentés.
2. **Analyse en direct** : barre de progression, agent actif et ce qu'il fait, activité en temps réel
   (bases interrogées, documents lus, appels au modèle), durée de chaque agent.
3. **Résultats** : synthèse téléchargeable (.md, .zip, BibTeX/RIS/CSV, diagramme PRISMA 2020), sources,
   sélection avec validation humaine des cas incertains, preuves, fiabilité, bilan des agents, détails techniques.

Chaque analyse est écrite dans `runs/<horodatage>-live/` (historique rechargeable, rien n'est écrasé ;
`SLR_RUNS_DIR` change le dossier). Le journal du suivi est `events.jsonl`.

## Les sept agents

| Agent | Rôle |
|---|---|
| Cadrage | questions de recherche, puis [requêtes pilotées par ces questions](#requêtes-de-recherche) |
| Recherche | OpenAlex, Crossref, Semantic Scholar |
| Sélection | filtre à règles, analyse LLM, validation humaine en cas de doute |
| Documents | textes intégraux en accès libre (repli sur le résumé) |
| Preuves | citations vérifiées mot pour mot dans la source |
| Synthèse | plan puis rédaction à partir des seules preuves vérifiées |
| Qualité | contrôle de chaque affirmation, correction de ce qui n'est pas soutenu |

## Requêtes de recherche

En mode live, les requêtes sont construites à partir de **chaque question de recherche** :

1. Le LLM décompose chaque RQ en concepts (synonymes, sigles, rôle essentiel / complémentaire / contextuel).
2. Du code Python, sans LLM, construit les requêtes (`core`, `broad`, `technical`, `methodological`,
   `application`, `focused`, et une version française quand les termes le permettent).
3. Un validateur contrôle la syntaxe booléenne, les concepts essentiels, les termes génériques et la redondance.

Seule une partie du plan est exécutée : la **requête principale** (technologie et domaine) sur les trois bases,
puis **une requête `focused` par RQ** sur OpenAlex (requête principale ET au moins un terme propre à la RQ).
La cible est d'environ 30 résultats bruts, pour limiter le nombre d'articles envoyés au screening LLM.
Le plan complet est enregistré dans `artifacts/search_plan.json`.

- Le plan demande **un appel au LLM**. S'il échoue, le pipeline revient à l'ancienne méthode (appel supplémentaire).
- Pour les modèles `gpt-oss`, le planificateur utilise le mode JSON de Groq, 8 192 jetons de sortie au plus et un
  raisonnement `low` (`tune_for_planning` dans `core/config.py`).

Tester **uniquement** cette partie :

```bash
python scripts/run_query_planning.py --mock      # aucun appel
python scripts/run_query_planning.py --live      # appel Groq réel (--topic, --rq répétable)
python scripts/compare_query_planning.py --live  # avant / après, avec volumes OpenAlex
```

Mesures et limites : [docs/AMELIORATION_REQUETES.md](docs/AMELIORATION_REQUETES.md).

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
│   ├── reporting/              # livrables : exports de références, diagramme PRISMA, accord filtre/LLM
│   │   └── references.py  prisma.py  agreement.py
│   ├── protocol/               # questions de recherche + plan de recherche
│   │   ├── research_questions.py   search_plan.py   handoff.py
│   │   └── query_planning/  # décomposition des RQ → construction → validation des requêtes
│   ├── search/                 # agent ReAct contrôlé + outils bibliographiques
│   │   ├── contracts.py   tools.py   real_tools.py   runtime.py
│   │   ├── policies.py    react_agent.py   workflow.py   demo.py
│   ├── screening/              # règles (A) + LLM (B) + comparaison + arbitre humain
│   │   ├── artifacts.py   screening_agent.py   llm_screening_agent.py
│   ├── documents/              # PDF open access → pages extraites
│   │   └── pdf_loader.py
│   ├── rag/                    # RAG simple puis agentique, preuves vérifiées
│   │   ├── rag_models.py  rag_pipeline.py  rag_artifacts.py
│   │   └── agentic_rag.py  agentic_rag_models.py  agentic_rag_runtime.py  agentic_rag_artifacts.py
│   ├── synthesis/              # plan → validation → exécution → replanning
│   │   └── planning_models.py  plan_and_execute.py  td07_runtime.py
│   ├── quality/                # QualityAgent, juge LLM, handoffs, pipeline fixe / superviseur
│   │   └── quality_models.py  quality_agent.py  orchestrator.py  td08_runtime.py
│   └── pipeline/               # orchestrateur : enchaîne tout, produit le rapport
│       ├── slr_pipeline.py     # étapes, handoffs, rapport
│       ├── slr_quality.py      # adaptateur synthèse → contrôle qualité (artefact d'écriture, réparation)
│       └── slr_components.py   # composants live (LLM/API/PDF) et offline (déterministes)
│
├── data/course_artifacts/      # artefacts du cours (entrées du mode offline et des tests)
├── docs/PIPELINE.md            # détail des handoffs TD à TD
├── app.py                      # interface Streamlit (streamlit run app.py)
├── scripts/                    # métriques, test isolé et comparaison des requêtes
├── tests/                      # miroir de slrresearch/ : core, protocol, search, screening, rag, synthesis, pipeline, reporting, ui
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

## Références et diagramme PRISMA

- `reporting/references.py` : export BibTeX, RIS et CSV (`references_all.*`, `references_included.*`), DOI normalisés, clés uniques.
- `reporting/prisma.py` : diagramme de flux PRISMA 2020 (SVG) construit uniquement avec les nombres réellement produits.

## Ligne de commande et tests

```bash
python run_slr.py --live --topic "Mon sujet"   # même pipeline, sans interface
pytest -q                                       # utilise un jeu de données enregistré, sans LLM ni réseau
```

`run_slr.py --offline` et `data/course_artifacts/` ne servent qu'aux tests et à l'intégration continue ;
ils ne sont pas proposés dans l'interface.

## Limites

Recherche limitée à trois bases et non exhaustive ; pas d'évaluation du risque de biais ; synthèse narrative
automatique, à relire avant toute décision ou publication.
