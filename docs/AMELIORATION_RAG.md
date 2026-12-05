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

# Lot 2 : recherche sémantique (embeddings denses, hybride, reranking, diversité)

## Choix techniques

- **Modèles locaux, déjà en cache** (aucun téléchargement pendant un run ; `SLR_ALLOW_MODEL_DOWNLOAD=1` l'autorise) :
  `paraphrase-multilingual-mpnet-base-v2` (embeddings, 768 dimensions, multilingue) et `BAAI/bge-reranker-v2-m3`
  (cross-encoder multilingue). Dépendance optionnelle : `pip install -r requirements-dense.txt` (torch CPU).
  Sans elle, ou sans modèle en cache, la chaîne revient seule au BM25 (message dans la console).
- **Pas de base vectorielle (Chroma, Qdrant).** La recherche se fait document par document (quelques dizaines
  de chunks) : un cosinus exact en mémoire prend quelques millisecondes et ne perd rien, contrairement à une
  recherche approchée. Les vecteurs et les scores du reranker sont gardés dans un cache SQLite
  (`core/vector_cache.py`, `.cache/embeddings/`) : un texte n'est encodé qu'une fois, tous runs confondus.
- `core/embeddings.py` (`DenseEmbeddings`, `build_dense_embeddings`), `core/reranker.py`, et dans
  `rag/retrieval.py` : `RetrievalConfig` + `configured_retrieve` (classements BM25 et denses → RRF × poids
  de section → reranking → MMR). Injecté par `SLRComponents.retrieval` et `SLRComponents.evidence_memory`.

## Banc renforcé

Le banc du lot 1 était saturé (1,0 partout) : il ne pouvait pas montrer l'apport du lot 2. Ajouts :
- **10 questions-sondes** (`probes` dans `benchmark.json`) sur les 2 textes intégraux (36 et 67 chunks), en
  FR et en EN, posées telles quelles, SANS les termes anglais du plan : elles mesurent la recherche par le sens ;
- **mesures du classement** : réponse au rang 1, dans le top 3 (ce qui entre dans le contexte), MRR, sur tous
  les chunks du document ; **temps de calcul** ; la configuration est enregistrée avec chaque mesure.

## Étapes et effet mesuré (`docs/RAG_METRIQUES.md`, étapes 7 à 14)

| Étape | RQ trouvées FR / EN | Sondes trouvées FR / EN | Sondes top 3 FR / EN | Sondes rang 1 FR / EN |
|---|---:|---:|---:|---:|
| 7. Référence (config. du lot 1) | 1,0 / 1,0 | 0,6 / 0,5 | 0,5 / 0,5 | 0,2 / 0,4 |
| 8. Embeddings denses (2e recherche) | 0,89 / 0,89 | 0,6 / 0,5 | 0,5 / 0,5 | 0,2 / 0,4 |
| 9. Hybride BM25 + dense (RRF) | 0,89 / 0,89 | 0,6 / 0,5 | 0,6 / 0,5 | 0,3 / 0,5 |
| 10. Poids de section adouci (0,25) | 0,89 / 0,89 | 0,9 / 0,8 | 0,9 / 0,8 | 0,3 / 0,6 |
| 11. Mémoire de l'agent : 6 chunks | 0,89 / **1,0** | 0,9 / 0,8 | 0,9 / 0,8 | 0,3 / 0,6 |
| 12. Diversité MMR (λ = 0,7) | 0,89 / 1,0 | **1,0 / 0,9** | 0,9 / 0,8 | 0,3 / 0,6 |
| 13. + reranking (optionnel) | 0,89 / 0,89 | 1,0 / 0,9 | **1,0 / 0,9** | **0,9 / 0,7** |
| Repli sans modèle (BM25, sections 0,25, mémoire 6) | **1,0 / 1,0** | 0,7 / 0,9 | 0,6 / 0,9 | 0,3 / 0,8 |
| 14. **Configuration live** (= 12) | 0,89 / 1,0 | 1,0 / 0,9 | 0,9 / 0,8 | 0,3 / 0,6 |

Ce que ces mesures ont appris :
- **Défaut du lot 1 corrigé (étape 10)** : le poids de section multipliait des scores RRF très resserrés
  (1/61 au rang 1, 1/80 au rang 20) par 0,75 à 1,3 : il écrasait le classement. À force 0,25, les sondes
  passent de 0,5 à 0,9 (FR) et 0,8 (EN). Corrigé aussi dans le repli sans modèle.
- **Défaut révélé par le dense (étape 11)** : l'agent ne gardait que 4 chunks ; la 2e recherche, aux scores
  normalisés à 1, évinçait la réponse classée 3e par la 1re. 6 chunks : ~15 % de contexte en plus (2 230 → 2 676 caractères).
- **Le dense aide surtout le français** : seul, il bat BM25 pour une question française sur un texte anglais,
  mais reste derrière BM25 en anglais (le repli sans modèle est même le meilleur en anglais : top 3 0,9, rang 1 0,8).
- **Le reranking donne le meilleur classement** (rang 1 : 0,9 en FR) mais n'ajoute aucun couple trouvé et coûte
  ~20 min de CPU pour le premier passage du banc (des minutes par run live, les textes étant nouveaux) :
  il a ensuite été repris sur 5 candidats seulement (voir « Lot 2, suite »).
- **Compromis assumé** : en hybride, un couple RQ en français est perdu (RQ2 × W7214516386 ; réponse au rang 6
  au lieu de 3). Ses réponses annotées sont indirectes (limites des solveurs classiques). En échange, les sondes
  françaises passent de 0,6 à 1,0.
- Le modèle de phrases tronque à 128 tokens : un essai « meilleure phrase du chunk » (max-sim) est gardé pour
  l'hybride ; encodé d'un bloc, le chunk n'était lu qu'à moitié.

## Test réel (Groq) avec la configuration live du lot 2

`data/rag_benchmark/live_checks/2026-11-29-lot2.json` (même run du 25/11, mêmes RQ françaises) : 7 preuves,
dont 2 tirées des textes intégraux, 5 conformes aux annotations, **0 jugée hors sujet** par le juge de
pertinence (2 au lot 1), 4 refus de sortie structurée sur 18 (8 au lot 1). Lecture honnête : les preuves sont
proches de celles du lot 1 (les RQ de ce run profitaient déjà des termes anglais du plan) et les deux 2es phrases
faibles sont les mêmes ; le « 0 hors sujet » tient aussi à la variabilité du juge. Le gain du lot 2 porte sur les
questions sans termes du plan (sondes). Défaut corrigé grâce à ce test : un titre en capitales
(« CONCLUSION AND OUTLOOK ») restait collé en tête de citation.

## Coût

- Premier encodage d'un run : chargement du modèle (~20 s) puis quelques secondes par article ; ensuite le cache.
- Aucun appel LLM de plus. Contexte envoyé à l'extraction : ~+15 % (mémoire de 6 chunks).
- Reranking (activé par défaut sur 5 candidats, voir plus bas) : ~100 s de CPU pour 18 couples (RQ, étude).

## Lot 2, suite : lenteur du reranker et taille des chunks

**Lenteur corrigée.** `configured_retrieve` notait `max(k, rerank_pool)` candidats : en live (k = 3 ou 6)
c'était bien 12, mais le banc demande tout le document pour mesurer le classement, et le reranker notait
alors jusqu'à 67 chunks par question (d'où ~20 min au premier passage). Il ne note plus jamais plus que
`rerank_pool` candidats ; les suivants gardent l'ordre de la fusion. Le banc mesure maintenant, en cache froid
(`--rerank-cold`, comme un run live dont les textes sont nouveaux), les paires notées et le temps du reranker.

**Taille des chunks** (configuration live sans reranker, `--chunk-size`) :

| Taille (car.) | RQ trouvées FR / EN | Sondes trouvées FR / EN | Sondes top 3 FR / EN | Contexte envoyé (car.) |
|---:|---:|---:|---:|---:|
| 800 | 0,89 / 0,89 | 0,8 / 0,9 | 0,7 / 0,9 | 2 461 |
| 1 200 (lot 1) | 0,89 / 1,0 | 1,0 / 0,9 | 0,9 / 0,8 | 2 676 |
| 1 600 | 1,0 / 1,0 | 0,7 / 0,9 | 0,6 / 0,9 | 3 519 |
| **2 000 (live)** | **1,0 / 1,0** | 0,9 / 0,9 | **0,9 / 0,9** | 3 962 |
| 2 400 | 1,0 / 1,0 | 0,9 / 0,9 | 0,9 / 0,9 | 3 977 |
| 2 800 | 1,0 / 1,0 | 0,9 / 1,0 | 0,9 / 1,0 | 4 269 |

2 000 caractères : le couple RQ français perdu en hybride est retrouvé, plus de réponses arrivent dans le
contexte, et c'est un plateau au-delà. Un chunk de 2 000 caractères tient dans la fenêtre de 512 tokens du
reranker (les plus grands seraient tronqués). Coût : ~330 tokens de plus par appel d'extraction.
`LIVE_CHUNK_SIZE` (`slr_components.py`) ; le banc garde 1 200 par défaut pour rester comparable au lot 1.
Le creux à 1 600 rappelle que le banc (19 couples) est sensible à un ou deux couples.

**Nombre de candidats rerankés** (chunks de 2 000, cache froid, `--rerank-cold --rerank-pool N`) :

| Candidats notés | RQ trouvées FR / EN | Sondes trouvées FR / EN | Sondes rang 1 FR / EN | Paires notées (preuves RQ, FR) | Temps reranker (preuves RQ, FR) |
|---:|---:|---:|---:|---:|---:|
| aucun | 1,0 / 1,0 | 0,9 / 0,9 | — | 0 | 0 s |
| 3 | 1,0 / 1,0 | 0,9 / 0,9 | 0,8 / 0,8 | 42 | 81 s |
| **5 (live)** | **1,0 / 1,0** | **1,0 / 1,0** | 0,9 / 0,8 | 51 | 100 s |
| 8 | 1,0 / 1,0 | 1,0 / 1,0 | 0,8 / 0,8 | 69 | 108 s |

5 candidats donnent le meilleur résultat ; 8 ou 12 ne font que coûter plus (la mesure à 12 a été arrêtée).
Le reranking est donc **activé par défaut en live sur 5 candidats** (`LIVE_RERANK_POOL`), `--no-rerank` le
coupe, et sans modèle local la chaîne s'en passe. Coût mesuré : ~2 s de CPU par paire notée, ~100 s pour les
18 couples (RQ, étude) d'un run comme celui du 25/11 ; il croît avec le nombre d'études retenues (le cache évite
de renoter un même passage). Sur ce CPU, c'est le poste le plus lent de l'étape de preuves.

# Suivi du RAG dans le rapport et l'interface

Pour qu'un utilisateur suive le comportement du RAG d'une analyse, sans lire les artefacts JSON :

- **Traces par couple (RQ, étude)** dans `slr_evidence.json` (`traces`) : source (texte intégral / résumé),
  recherches de l'agent (outil, requête, résultats), passages retenus (page, section, score), nombre de
  propositions du LLM, résultat (`evidence`, `abstained`, `rejected`, `no_passage`), preuves et causes.
- **Indicateurs** (`rag/diagnostics.py`, `rag_behaviour`) : taux de sélection et **taux de rejet des
  propositions**, abstentions, couples couverts (dont textes intégraux), doublons, citations à relire,
  sections d'où viennent les preuves, recherches par couple, preuves de remplacement.
- **Rapport** (`slr_report.md`, section 4) : sous-section « Comportement du RAG » (indicateurs, causes de
  non-sélection regroupées, suivi par couple). Elle s'affiche aussi quand le run s'arrête faute de preuve.
- **Interface**, onglet « 📚 Preuves » : cartes d'indicateurs (le détail en infobulle), nombres bruts, causes
  de non-sélection, tableau de suivi par couple filtrable par résultat. Les analyses antérieures s'affichent
  avec les informations disponibles (source et passages inconnus).
- **Métriques de run** (`scripts/calculate_metrics.py`, `evidence.rag`) : mêmes taux, pour comparer les runs.
  Exemple, run du 25/11 : 4 propositions, 100 % sélectionnées, 0 % de rejet, 78 % d'abstentions.

Définitions : une *proposition* est une phrase proposée par le LLM ; elle est *sélectionnée* si elle passe la
vérification mot pour mot (et n'est pas un doublon), *rejetée* si la vérification échoue ou demande une
relecture. Une *abstention* n'est pas une proposition (aucune phrase ne répond).

# Humain dans la boucle du RAG et auto-évaluation

**Objectif** : ne solliciter l'humain que lorsque le RAG se trompe probablement, et apprendre de ses décisions.

**Quand l'humain est sollicité** (`pipeline/human_feedback.py`, `core/feedback.py`) : seulement quand deux
contrôles automatiques se contredisent.
- `near_quote` : la phrase proposée par le LLM n'est pas exacte mais presque (similarité ≥ 0,85). Le RAG retrouve
  la phrase EXACTE la plus proche dans la source : c'est elle que l'humain valide (la citation reste exacte).
  Décision provisoire du RAG : accepter à partir de 0,95, sinon rejeter ; confiance = distance au seuil.
- `quality_flag` : une preuve sélectionnée par le RAG est contestée par le contrôle qualité (hors sujet,
  chiffre absent de la citation). Décision provisoire du RAG : la garder.

**Qui tranche** (`ReviewPolicy`, dans l'ordre) :
1. une décision humaine déjà prise sur la même question et la même phrase (mémoire `runs/rag_feedback.jsonl`,
   ignorée par git, commune à toutes les analyses) : jamais redemandée ;
2. le RAG seul, si sur ce type de cas il a eu raison au moins 90 % du temps sur au moins 8 décisions humaines et
   qu'il est sûr de lui (confiance ≥ 0,5) ; s'il s'est trompé au moins 90 % du temps, l'inverse de sa décision ;
3. sinon l'humain : le cas entre dans la file `evidence_review_queue.json` (10 cas au plus, les plus incertains
   d'abord). En attendant, la chaîne applique son comportement automatique (citation rejetée, preuve contestée
   retirée ou remplacée).

**Auto-évaluation du RAG** : chaque décision humaine est comparée à la décision provisoire du RAG. Mesures
(`feedback_metrics`) : accord RAG / humain, part des cas soumis où le RAG se trompait vraiment (plus elle est
haute, mieux l'humain est ciblé), kappa de Cohen, détail par type de cas, et seuil recalibré pour les citations
presque exactes (proposé, jamais appliqué seul, à partir de 8 décisions).

**Où le voir** :
- interface, onglet « 📚 Preuves » : encadré « À valider » (phrase, proposition du LLM, motif du doute, décision
  provisoire du RAG et sa confiance, choix + justification obligatoire, relance) et cas tranchés sans solliciter ;
- interface, onglet « 🛡️ Fiabilité » : auto-évaluation du RAG, toutes analyses confondues ;
- rapport, section 4 : « Validation humaine des preuves » ; `calculate_metrics.py` : `evidence.human_in_the_loop`.

**Application** : comme pour la sélection des études, les décisions sont appliquées à la relance (cache LLM :
relance rapide). Une citation presque exacte acceptée devient une preuve dont le texte est la phrase exacte de la
source ; une preuve contestée et maintenue n'est plus soumise au juge LLM (appel économisé).

# Précision, rappel et abstentions du RAG

Le banc mesurait déjà le **rappel** sous d'autres noms : « couples trouvés » (rappel par couple : au moins une
réponse est présentée au LLM), « réponses dans le contexte » (rappel@k des phrases annotées), MRR, rang 1 et
top 3 (qualité du classement). Il manquait la **précision**, et tout ce qui porte sur les preuves réellement
retenues par le LLM. Calculs : `rag/evidence_metrics.py` (matrice par couple), `core/stats.py` (intervalle de
Wilson) ; tableaux dans [`RAG_METRIQUES.md`](RAG_METRIQUES.md) (entrée 17 et section « Preuves réelles »).

## Précision du contexte@k (banc à oracle, configuration live finale)

Passages envoyés au LLM qui contiennent une réponse annotée, sur les 9 couples annotés :

| | FR | EN |
|---|---:|---:|
| Tous les couples | 0,73 | 0,79 |
| Textes intégraux seulement (2 couples) | 0,50 | 0,57 |
| Passages par contexte (tous / textes intégraux) | 2,0 / 4,0 | 1,9 / 3,5 |

Le contexte est plus court que prévu (≈ 2 passages, pas 6) : un résumé ne fait qu'un passage, et l'agent
s'arrête dès qu'il a assez de matière. Sur les textes intégraux, environ un passage sur deux est du bruit.
C'est un indicateur du bruit envoyé au LLM, pas une note ; 2 couples seulement en texte intégral.

## Preuves réelles (rejeux Groq enregistrés, 18 couples : 9 annotés, 9 sans réponse)

| | Avant (run du 25/11) | Lot 1, tirage 1 | Lot 1, tirage 2 | Lot 2 |
|---|---|---|---|---|
| Précision stricte des preuves | 0,50 (2/4) | 0,86 (6/7) | 0,71 (5/7) | 0,71 (5/7 ; IC95 0,36–0,92) |
| Précision relâchée (juge LLM) | 0,50 (2/4) | 0,71 (5/7) | 0,71 (5/7) | 1,00 (7/7) |
| Couples annotés avec ≥ 1 preuve | 0,44 (4/9) | 0,56 (5/9) | 0,44 (4/9) | 0,44 (4/9) |
| Couples annotés avec une preuve **conforme** (rappel) | 0,22 (2/9) | 0,44 (4/9) | 0,44 (4/9) | 0,44 (4/9 ; IC95 0,19–0,73) |
| Abstentions correctes (spécificité) | 1,00 (9/9) | 1,00 (9/9) | 1,00 (9/9) | 1,00 (9/9 ; IC95 0,70–1,00) |
| VP / FP / FN / VN | 2 / 2 / 5 / 9 | 4 / 1 / 4 / 9 | 4 / 0 / 5 / 9 | 4 / 0 / 5 / 9 |
| Précision par couple · F1 | 0,50 · 0,31 | 0,80 · 0,57 | 1,00 · 0,61 | 1,00 · 0,61 |

Lecture :

- **Précision des preuves** : 0,50 → 0,71. L'intervalle de confiance reste large (7 preuves).
- **Rappel** : le nombre de couples annotés qui reçoivent une preuve ne bouge pas (4/9), mais avant, 2 de ces
  4 preuves étaient non conformes (même phrase générique réutilisée pour RQ1 et RQ3). En ne comptant que les
  preuves conformes, le rappel passe de 2/9 à 4/9. Il plafonne ensuite à 0,44 : 5 couples annotés restent sans
  preuve, alors que le banc à oracle les retrouve tous (« couples trouvés » 1,0). **La perte n'est donc plus dans
  la recherche mais dans le choix du LLM, qui s'abstient** sur ces couples (RQ1 × W4414054255, RQ1 × W4404030263,
  RQ2 × W7214516386, RQ2 × W4414054255, RQ3 × W4414054255).
- **Abstentions** : 9/9 dans tous les rejeux. Le système mise sur l'abstention et ne fabrique pas de preuve
  sur les couples sans réponse ; le prix est le rappel ci-dessus.
- La précision relâchée vient du juge de pertinence (LLM), pas d'un humain : c'est un proxy. Une validation
  humaine se note avec `human_valid: true/false` sur les preuves d'un rejeu ; elle n'a pas encore été faite.

`scripts/replay_rag.py` enregistre désormais ces mesures (`metrics.before`, `metrics.after`) dans chaque
nouveau rejeu ; les deux rejeux existants ont été recalculés à partir de leurs preuves enregistrées, sans
nouvel appel.

## Les deux autres trous de mesure

- **Sélection des articles** : le kappa compare les règles au LLM, pas le LLM à l'humain. `calculate_metrics.py`
  (`screening.llm_vs_human`) et le rapport (section PRISMA) donnent maintenant précision, rappel, F1 et kappa
  du LLM face aux décisions humaines. **Aucun run enregistré n'a encore de décision humaine** (tous les cas
  arbitrables sont *pending*) : la mesure est vide tant que personne n'a arbitré. Elle ne portera que sur les
  cas arbitrés, donc les plus difficiles, et non sur un échantillon aléatoire.
- **Rappel de la recherche bibliographique** : non mesuré. Il faut un ensemble de référence, par exemple les
  articles cités par une revue existante sur l'IA générative et la maintenance prédictive, puis compter ceux
  que les requêtes retrouvent.

# Prompt d'extraction : réponses partielles acceptées (01/12/2026)

## Diagnostic (sans appel LLM)

Les contextes envoyés au LLM ont été reconstruits avec la configuration live (dense + hybride + MMR 0,7 +
rerank@5, chunks de 2 000 caractères) pour les 5 couples annotés manqués du rejeu du 29/11. **Dans les 5 cas,
la phrase annotée figurait parmi les phrases numérotées présentées au LLM** (rangs 21 et 25 sur 26, 7 sur 8,
2 sur 8, 7 sur 8, 3 sur 5). Le rappel n'était donc pas limité par la recherche mais par le prompt, qui
demandait de préférer un résultat chiffré, d'éviter le contexte et de s'abstenir en cas de doute. Les
réponses manquées sont qualitatives : bénéfice annoncé dans un résumé (« GANs for data augmentation… aims to
improve failure prediction »), limite des approches traditionnelles opposée à la proposition, capacité de la
méthode.

## Changement

`sentence_extractor.build_prompt` : une réponse partielle suffit si elle porte sur l'aspect précis demandé ;
les preuves sont hiérarchisées (résultat chiffré > conclusion des auteurs > apport ou bénéfice attribué à leur
propre approche > limite des approches traditionnelles opposée à la proposition, si la question porte sur
cette comparaison) ; ne comptent pas un autre aspect, le contexte sans lien, la description de méthode, un
autre travail cité. L'exemple d'« autre aspect » du prompt est volontairement étranger au banc. Aucun
changement de recherche, de filtrage des candidates ni de vérification mot pour mot.

## Effet mesuré (rejeu Groq réel, `live_checks/2026-12-01-prompt.json`, 18 couples : 9 annotés, 9 sans réponse)

| Mesure | Lot 2 (29/11) | Prompt (01/12) |
|---|---|---|
| VP · FP · FN · VN (couples) | 4 · 0 · 5 · 9 | 6 · 1 · 3 · 8 |
| Rappel par couple | 4/9 = 0,44 (IC 0,19–0,73) | **6/9 = 0,67** (IC 0,35–0,88) |
| Précision par couple | 4/4 = 1,00 | 6/7 = 0,86 (IC 0,49–0,97) |
| F1 par couple | 0,61 | **0,75** |
| Abstentions correctes | 9/9 | 8/9 = 0,89 (IC 0,57–0,98) |
| Précision stricte des preuves | 5/7 = 0,71 (IC 0,36–0,92) | 7/12 = 0,58 (IC 0,32–0,81) |
| Précision relâchée (juge LLM) | 7/7 = 1,00 | 8/12 = 0,67 (IC 0,39–0,86) |

Lecture :

- **Gagné** : 2 couples annotés de plus reçoivent une preuve conforme (RQ3 × W4414054255, RQ2 × W4414054255),
  et les preuves conformes passent de 5 à 7.
- **Perdu** : 1 abstention correcte (RQ2 × W7203924579, gestion d'archives de ponts : 2 phrases hors sujet,
  aussi jugées hors sujet par le juge). La **2e phrase** (`max_picks=2`) est devenue moins sélective : sur les
  5 preuves non conformes, 2 forment ce faux positif et 3 sont des secondes phrases ajoutées à un couple déjà
  correct (dont « independent
  studies… (Noy und Zhang 2023) », un autre travail cité en auteur-année, que le filtre `cites_other_work` ne
  repère pas : il ne connaît que les appels numériques « [12] »).
- **Toujours manqués** : les 2 couples annotés de RQ1 (W4414054255, W4404030263) — le modèle s'abstient
  encore sur la question « dans quelle mesure… améliore la précision », qui appelle une réponse chiffrée que
  ces résumés ne donnent pas — et RQ2 × W7214516386 (texte intégral, phrases-réponses aux rangs 21 et 25).
- Bilan : meilleur au niveau des couples (F1 0,61 → 0,75), moins précis au niveau des preuves. Avec 9 couples
  annotés (un couple pèse 0,11) et des intervalles qui se recouvrent, aucun écart n'est significatif.

## Correction : 2e phrase et citations auteur-année (`live_checks/2026-12-01-prompt-v2.json`)

Deux changements pour récupérer la précision perdue :

- Prompt (mode `max_picks=2`) : une 2e phrase seulement si c'est elle-même un résultat ou une conclusion des
  auteurs ; sinon, une seule phrase.
- `cites_other_work` écarte aussi les citations auteur-année (« (Noy und Zhang 2023) », « Smith et al. (2021) »),
  mais **seulement si la phrase rapporte un autre travail** (studies, show, found, reported…). Une première
  version sans cette condition écartait 45 phrases du banc, dont la phrase-réponse d'une sonde (« powered by the
  Llama-2-70b-model (Touvron et al. 2023) » : la citation crédite un outil de l'article). La version retenue en
  écarte 5, aucune annotée ; le banc à oracle est inchangé (entrée 20 : seul le nombre moyen de candidates baisse,
  13,33 → 13,22 en FR).

| Mesure | Lot 2 (29/11) | Prompt (01/12) | **Prompt corrigé** |
|---|---|---|---|
| VP · FP · FN · VN (couples) | 4 · 0 · 5 · 9 | 6 · 1 · 3 · 8 | 6 · 1 · 3 · 8 |
| Rappel par couple | 4/9 = 0,44 | 6/9 = 0,67 | **6/9 = 0,67** (IC 0,35–0,88) |
| F1 par couple | 0,61 | 0,75 | **0,75** |
| Abstentions correctes | 9/9 | 8/9 | 8/9 = 0,89 (IC 0,56–0,98) |
| Précision stricte des preuves | 5/7 = 0,71 | 7/12 = 0,58 | **7/10 = 0,70** (IC 0,40–0,89) |
| Précision relâchée (juge LLM) | 7/7 | 8/12 | 6/10 = 0,60 (IC 0,31–0,83) |

Lecture :

- La précision des preuves revient au niveau du lot 2 (0,70 contre 0,71), avec 2 couples annotés de plus
  couverts : le gain de rappel est conservé.
- **RQ1 reçoit sa première preuve conforme** (W4404030263 : « Thanks to the use of synthetic data… it becomes
  possible to predict the conditions in which the ESP function will start degrading »). En contrepartie, RQ2 ×
  W4414054255 (limite des approches traditionnelles) n'est plus couvert : même score par couple, couples
  différents. Avec 9 couples, l'écart d'un couple relève du bruit d'un appel LLM à l'autre.
- La phrase « independent studies… (Noy und Zhang 2023) » n'est plus proposée au modèle.
- Restent 3 preuves non conformes : le faux positif des archives de ponts (RQ2 × W7203924579, 1 phrase au lieu
  de 2) et deux secondes phrases (W4404030263 pour RQ1, W4417455619 pour RQ2).
- La précision relâchée baisse (6/10), mais le juge LLM marque hors sujet une preuve conforme à l'annotation
  (RQ2 × W4404030263, « reducing downtime ») : c'est un proxy bruité.
- **Coût à surveiller** : dans ce rejeu, la sortie structurée de `SentencePicks` a été refusée par Groq sur
  environ 13 couples sur 18 (`BadRequestError` / `OutputParserException`), chaque fois rattrapée par le repli JSON
  (un 2e appel). Les rejeux précédents n'ont pas gardé leur log : on ne peut pas dire si le nouveau prompt en est
  la cause. À vérifier au prochain run live (compter les replis dans `events.jsonl`).

Limites communes : 9 couples annotés (un couple pèse 0,11), un seul sujet, une seule annotatrice ; aucun écart
n'est significatif. Piste restante : valider ces preuves par un humain (`human_valid`).

# Temps d'exécution du RAG (05/12/2026)

Question posée : une base vectorielle réduirait-elle le temps de l'étape preuves ? **Non.** La recherche se
fait document par document (13 chunks en moyenne, 51 au plus) : comparer quelques dizaines de vecteurs prend
des microsecondes. Le temps part dans les deux modèles locaux sur CPU, que la base ne changerait pas.

## Diagnostic (`scripts/profile_rag.py`, sans appel Groq)

Le script rejoue l'étape preuves d'un run live avec les composants live. Les réponses LLM viennent uniquement
du cache disque (tout appel absent du cache est refusé). Le rejeu est fidèle : mêmes 45 preuves que le run.

Run `20261205-155505-live` (39 couples, 4 textes intégraux + 9 résumés ; étape preuves : 409 s dans le run) :

| Mesure | Temps |
|---|---|
| Caches de vecteurs et de reranking chauds | 3,8 s |
| Caches froids (corpus neuf) | **340 s**, presque tout dans les modèles locaux |
| Reranker `bge-reranker-v2-m3` seul | ~1,75 s par paire (chunk de 2 000 caractères) ; 119 paires distinctes |
| Encodeur `paraphrase-multilingual-mpnet` seul | ~17 phrases/s ; 1 594 phrases demandées pour 1 404 distinctes |

Donc environ 340 s sur 409 s viennent du CPU local, et non de Groq. Quatre causes, toutes corrigibles sans
changer les résultats :

1. Encodeur et reranker avaient chacun leur verrou. Avec 2 couples en parallèle, ils tournaient en même temps
   et se disputaient les cœurs : c'était plus lent qu'en séquentiel.
2. PyTorch n'utilisait que 4 threads sur 8. Avec 8 threads : reranker 1,4× plus rapide, encodeur 1,25×, pour
   des sorties identiques à 1e-6 près.
3. Les chunks se chevauchent : une même phrase était encodée deux fois dans un même appel.
4. Un résumé seul ne fait qu'un chunk, et il passait quand même par le reranker (54 appels sur 78), alors qu'il
   n'y a rien à reclasser.

## Changements

- `core/embeddings.INFERENCE_LOCK` : un seul verrou d'inférence pour l'encodeur et le reranker, et
  `use_all_cores()` (tous les threads logiques ; `SLR_TORCH_THREADS` pour forcer une valeur).
- `unique_missing` : chaque texte (ou paire) absent du cache n'est calculé qu'une fois par appel.
- `configured_retrieve` : pas de reranking quand il n'y a qu'un seul candidat.
- Préchauffage : pendant les téléchargements de l'étape documents (réseau, CPU libre), chaque texte intégral
  obtenu est encodé en arrière-plan (`prewarm_dense_cache`, `slr_pipeline.prewarming_fetcher`). Il encode
  exactement les phrases que la recherche dense demandera (`chunk_sentence_groups`, partagé), et l'étape
  documents attend la fin du préchauffage avant les preuves.

Écarté : la quantification int8. Elle rend le reranker 2,4× plus rapide, mais elle change l'ordre des
candidats (scores 0,31 → 0,09) : les performances ne seraient plus garanties.

## Effet mesuré (caches froids, même run, 0 appel Groq)

| Version | Étape preuves | Préchauffage (pendant les téléchargements) | Preuves | Sélection des passages |
|---|---|---|---|---|
| Avant | 340 s | — | 45, identiques au run | référence |
| Verrou commun + cœurs + dédoublonnage + 1 candidat | 259 s (−24 %) | — | identiques | identique |
| + préchauffage | **143 s (−58 %)** | 78 s | identiques | identique |

« Identique » veut dire mêmes empreintes des preuves (`bd89b4e2ba1e974b`) et des passages sélectionnés
(`ccdf4aa80a4017dd`). Le banc à oracle (`docs/RAG_METRIQUES.md`, étape 23) donne aussi les mêmes métriques de
qualité qu'à l'étape 22 (hit@1/3, MRR, précision du contexte, sondes, FR et EN) : seuls les temps changent.

Limites :
- Le préchauffage ne masque l'encodage que si les téléchargements durent au moins autant (66 s dans ce run,
  contre 78 s d'encodage) : quelques secondes peuvent s'ajouter à l'étape documents.
- Les textes obtenus par la rétroaction ne sont pas préchauffés.
- Le reranker reste le premier poste de temps (~1,25 s par paire avec 8 threads). Le réduire sans changer les
  scores demanderait un autre moteur d'exécution (ONNX Runtime en fp32, dépendance non installée), à mesurer de
  la même façon.
