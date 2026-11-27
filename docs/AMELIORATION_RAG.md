# Amélioration de la récupération documentaire et du RAG (lot 1)

Constat de départ (run live du 25/11/2026, sujet « IA générative et maintenance prédictive ») : 6 études
incluses, 2 textes intégraux, 4 preuves vérifiées, **toutes tirées de résumés**. Les 2 textes intégraux
n'ont donné aucune preuve : la bonne phrase n'était jamais présentée au LLM. Mesures du run :
`python scripts/calculate_metrics.py runs/20261125-134636-live` (78 % d'abstentions, budget épuisé
sur 100 % des couples, 0 % des couples texte intégral avec une preuve).

## Comment l'impact est mesuré

`python scripts/evaluate_rag.py --label "..."` évalue la chaîne `evidence_stage` sur un banc fixe, **sans
LLM ni réseau**, ajoute le résultat à `data/rag_benchmark/history.jsonl` et régénère
[`RAG_METRIQUES.md`](RAG_METRIQUES.md) (une ligne par changement). `--dry-run` mesure sans enregistrer.

- Banc : `data/rag_benchmark/benchmark.json` = les 2 textes intégraux et 4 résumés du run live, les 3 RQ
  **en français et en anglais**, et pour 9 couples (RQ, étude) les phrases qui y répondent (annotées à la
  main, à relire). Les 9 autres couples n'ont pas de réponse : l'abstention y est la bonne sortie.
- Le plan de requêtes est celui de la décomposition réelle enregistrée
  (`tests/protocol/fixtures/pdm_live_gpt_oss_20b.json`), rejouée sans appel.
- Le LLM est remplacé par un **oracle** qui choisit la phrase annotée *si elle lui est présentée*. On mesure
  donc ce qui limite le LLM en amont (découpage, retrieval, filtres, vérification), pas la qualité de son choix.
- `tests/pipeline/test_rag_benchmark.py` fixe des seuils de non-régression sur ces mesures.
- Pour un run réel, `scripts/calculate_metrics.py` donne maintenant une section `evidence.rag` (abstentions,
  rejets, doublons, preuves par texte intégral, réparations) : à comparer avant/après sur un même sujet.

## Changements et effet mesuré

| Étape | Changement | Effet principal (banc) |
|---|---|---|
| 0 | Référence | Couples trouvés FR 0,56 / EN 0,67 ; textes intégraux FR **0/2** |
| 1a | BM25 (`rag/retrieval.py`) : mots vides FR+EN, accents neutralisés, racinisation légère | FR 0,67, textes intégraux FR 1/2 |
| 1b | Multi-requête fusionnée par RRF : RQ + termes anglais du plan (`rq_retrieval_queries`) + requêtes des facettes | FR 0,78, textes intégraux FR 2/2 |
| 2a | Découpage en fenêtres de phrases entières (`rag/chunking.py`), phrase coupée par un saut de page recollée | réponses entières dans un chunk 0,94 → 1,0 ; EN 1,0 |
| 2b | Sections détectées, score pondéré (résultats ×1,3, introduction ×0,75, bibliographie ×0,3) | FR et EN 1,0, textes intégraux 2/2 dans les deux langues |
| 3a | Facettes sur mots entiers (« ai » ≠ « maintain »), « % » retiré ; décideur programmé en live | couverture honnête (budget épuisé 0,67 → 0,83) ; −1 appel LLM par couple |
| 3b | Jusqu'à 2 preuves par couple en un seul appel ; une phrase déjà retenue pour une autre RQ est écartée si une autre preuve existe | preuves oracle 9 → 11 (texte intégral 2 → 3) |
| 4 | Vérification par fenêtre (`partial_ratio`) ; filtre « [n] » gardé seulement hors « we/our/this study » | quasi-citation → relecture 0 → 100 % ; citation d'un autre article toujours rejetée (100 %) |
| 5 | Réparation `quality→rag` par **nouvelle recherche** (`make_evidence_repairer`) | 0 → 75 % des affirmations signalées remplacées par une autre réponse |

Le détail chiffré, mesure par mesure, est dans [`RAG_METRIQUES.md`](RAG_METRIQUES.md).

## Test réel (Groq, gpt-oss-20b) sur le run du 25/11

`python scripts/replay_rag.py runs/20261125-134636-live <sortie.json>` rejoue la seule étape RAG avec le LLM,
sur les documents et RQ (en français) du run. Les résultats sont conservés dans
`data/rag_benchmark/live_checks/2026-11-27.json`. Deux tirages, le LLM n'étant pas déterministe :

| | Avant (run du 25/11) | Après, tirage 1 | Après, tirage 2 |
|---|---:|---:|---:|
| Preuves vérifiées | 4 | 7 | 7 |
| … tirées d'un texte intégral | **0** | **2** | **2** |
| … conformes aux réponses annotées | 2 | 6 | 5 |
| … jugées hors sujet par le juge de pertinence | 2 | 2 | 2 |
| Preuves pertinentes (non hors sujet) | 2 (RQ2 seule) | 5 (RQ2, RQ3) | 5 (RQ2, RQ3) |

- Les deux textes intégraux donnent enfin leurs résultats (MTTR −25 % et −30 % face au groupe témoin).
- RQ3 reçoit une vraie phrase sur les données synthétiques, au lieu de la phrase générique que l'ancien run
  réutilisait pour les 3 RQ (règle de dédoublonnage).
- Les preuves hors sujet restantes sont surtout des 2es phrases faibles ; le juge de pertinence les signale,
  puis la réparation `quality→rag` les remplace ou le Writer les retire. Dans le tirage 1, le juge a
  aussi confondu deux affirmations portant la même citation (E1 et E4).
- RQ1 (précision des prédictions de panne) reste sans preuve pertinente : le corpus de ce run n'en contient
  presque pas (seulement deux phrases de résumé, faibles). C'est la recherche bibliographique qu'il faut
  élargir, pas le RAG.
- Défaut trouvé et corrigé par ce test : le prompt multiple décrivait la sortie comme du JSON
  (« {sentence_id, answer} ») et gpt-oss écrivait du texte au lieu d'appeler l'outil (`tool_use_failed`
  18/18, chaque couple coûtait un 2e appel de repli). Après correction : 8/18, presque tous sur des couples
  sans réponse, où le modèle répond « aucune » en texte ; le repli JSON reste correct.

## Ce qui change dans la chaîne

- **Langue des RQ** : une RQ peut être en français ou en anglais. Elle reste la première requête ; les termes
  anglais de son plan (concepts essentiels, puis les autres) et les requêtes des facettes sont ajoutés.
  Sans plan (repli historique), les termes anglais dérivés du sujet servent à toutes les RQ.
- **Chunks** : `Chunk.section` (vide si inconnue) ; identifiants `…_p3_s4` (fenêtre de phrases). L'extracteur
  ne jette plus la première phrase de ces chunks (elle est entière).
- **Outils de l'agent** (`evidence_tools`) : `lexical` = BM25 multi-requête, `semantic` = embeddings injectés ;
  scores ramenés à [0, 1] pour que la fusion des deux cycles compare des valeurs comparables.
- **Extraction live** : `build_sentence_extractor(model, max_picks=2)` (un appel, 0 à 2 phrases) ;
  `SLRComponents.evidence_per_pair`. Nouveau statut de rejet `duplicate`, compté à part dans le rapport.
- **Qualité** : `quality_stage(..., evidence_repairer=...)`. Une affirmation signalée reçoit une tentative
  de nouvelle recherche dans la même étude (contexte doublé, phrases déjà utilisées masquées) ; la preuve
  trouvée est vérifiée mot pour mot, remplace l'affirmation (`A2-r`), puis est réévaluée par Quality et le
  juge de pertinence. Sans preuve, l'affirmation est retirée comme avant. Activé en live
  (`SLRComponents.repair_evidence`), artefact `slr_evidence_repairs.json`.

## Coût LLM en live

- −1 appel par couple (RQ, étude) : le décideur LLM du TD06 n'est plus utilisé (même requête que le décideur
  programmé). Sur le run du 25/11 : 18 appels en moins.
- +1 appel d'extraction par affirmation signalée par Quality (au plus une tentative chacune).
- L'extraction multiple ne coûte pas d'appel supplémentaire (réponse un peu plus longue). Les prompts
  d'extraction ont changé : les entrées correspondantes du cache `.cache/llm/` ne servent plus.

## Limites de la mesure

- Banc petit (9 couples avec réponse, 17 phrases annotées), un seul sujet, annotations par une seule
  personne : les écarts d'un couple pèsent 0,11. À enrichir au fil des runs (ajouter documents et `gold`).
- L'oracle ne dit rien du choix du LLM : un run live reste nécessaire pour confirmer (non fait ici, il
  consomme du quota Groq).
- Facettes génériques (`default_facet_provider`) dans le banc ; en live elles viennent du LLM.
- Les embeddings restent le hachage lexical : le lot 2 (embeddings denses multilingues, recherche hybride,
  reranking) se mesurera sur le même banc.
