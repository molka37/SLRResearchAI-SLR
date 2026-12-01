# Amélioration : périmètre PICOC du protocole

## Ce qui a changé

Le PICOC (Population, Intervention, Comparaison, Résultat, Contexte ; Petticrew & Roberts 2006, Kitchenham &
Charters 2007) est dérivé des facettes de la décomposition des questions de recherche, **sans appel LLM
supplémentaire** :

| Facette du plan | Élément PICOC |
|---|---|
| task, data | Population |
| technology, method | Intervention |
| baseline | Comparaison |
| outcome | Résultat |
| context | Contexte |

Code : `slrresearch/core/picoc.py` (contrat partagé), `slrresearch/protocol/query_planning/picoc.py`
(dérivation). Le PICOC est enregistré dans `search_plan.json`, affiché dans le rapport (section 1) et dans
l'onglet Sources de l'interface, et transmis au screening LLM comme critères d'éligibilité : une étude est
incluse si elle porte sur la population ET l'intervention. L'option `--no-picoc` (`SLRConfig.picoc_screening`)
le coupe pour comparer.

## Mesure 1 : complétude du PICOC (0 appel)

Sur les trois décompositions Groq enregistrées (`tests/protocol/fixtures/`), les cinq éléments sont toujours
renseignés. Dans 2 décompositions sur 3, la RQ2 n'a pas de population : le modèle classe le domaine
(maintenance prédictive) en contexte. Le rapport le signale désormais.

## Mesure 2 : screening LLM sans / avec PICOC (2026-12-01, 40 appels Groq)

`python scripts/compare_picoc_screening.py --replay data/picoc_screening/20261201-pdm` (0 appel ; titres lus
dans le run source `runs/20261125-134636-live`, à conserver localement).

Corpus : 20 articles du run du 25/11 (« Impact de l'IA générative sur la maintenance prédictive
industrielle »). Le filtre à règles A est identique (termes d'inclusion du run source : `maintenance
planning`, `generative ai`, `large language model`, `gpt`) ; seul le prompt du screening B change.

| Variante | B include | B exclude | B uncertain | Accord A/B | κ A/B | Auto | Humain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Run source (sans PICOC, 1er tirage) | 7 | 10 | 3 | 9/20 | 0,267 | 6/20 | 14/20 |
| Sans PICOC (2e tirage) | 7 | 11 | 2 | 9/20 | 0,290 | 6/20 | 14/20 |
| Avec PICOC | 3 | 15 | 2 | 5/20 | 0,143 | 2/20 | 18/20 |

- Bruit du LLM (deux tirages sans PICOC) : 1 décision sur 20 change (uncertain → exclude).
- Effet du PICOC : 4 décisions sur 20 changent, toutes include → exclude. Ce sont des articles de
  **planification** de maintenance par LLM (chatbot de maintenance, archives de ponts, ordonnancement MRO
  aéronautique, maintenance de parcs éoliens), pas de maintenance **prédictive**. Le LLM cite à chaque fois la
  population absente (« Predictive Failure Prediction … absent »).
- Les 3 articles encore inclus sont en plein sujet (LLM pour la maintenance prédictive, jumeau numérique avec
  IA générative, GAN générant des données de panne synthétiques pour des pompes).

### Lecture

- Le PICOC rend le screening LLM **plus strict et aligné sur le périmètre** : il écarte les faux positifs liés à
  une homonymie de domaine (« maintenance planning »). Ce jugement est une relecture des résumés, pas une
  décision humaine enregistrée : aucune vérité terrain n'existe pour ce corpus, donc ni précision ni rappel.
- La baisse de l'accord A/B (κ 0,29 → 0,14) ne signale pas une dégradation : A appliquait les termes de
  l'ancienne méthode de repli (`maintenance planning`), hors périmètre ; ce run date d'avant le plan de
  requêtes. Le coût réel est de **4 cas de plus envoyés à l'humain** (14 → 18 sur 20) tant que A et B ne
  partagent pas le même périmètre. Avec le plan de requêtes, A reçoit les termes du plan (« Predictive
  Maintenance »), ce qui devrait réduire cet écart : à mesurer sur un nouveau run live.
- Échantillon petit (20 articles, 4 changements) : effet observé, pas une estimation de taux.
- Deux appels « avec PICOC » ont d'abord échoué sur la limite de débit Groq (429) ; ils ont été relancés seuls
  (1er essai conservé : `avec_picoc_essai1.json`).

## Mesure 3 : trop de cas envoyés à l'humain, deux règles corrigées (0 appel)

Avec le PICOC dans le prompt seulement, 18 articles sur 20 partaient à l'humain. Causes (variante avec PICOC) :

| Cause | Articles |
|---|---:|
| Le filtre A ne trouve aucun mot-clé → « uncertain » → humain, même si le LLM est sûr (≥ 0,9) avec citation vérifiée | 8 |
| A inclut sur un seul terme (`gpt`, `large language model`, `maintenance planning`) alors que le LLM exclut | 7 |
| Résumé absent (humain légitime) | 3 |

Les termes d'exclusion saisis (`clinical trial`, `médicine`) n'apparaissent dans aucun article, mais les enrichir
ne règle rien : les hors-sujet sont imprévisibles (mandrills, gêne olfactive, eaux d'irrigation) et le candidat
évident, `maintenance planning`, exclurait l'article le plus pertinent (« Generative large language models for
predictive maintenance planning »).

Deux règles, dans `pipeline/stages/screening.py` (le code acquis du TD05 n'est pas modifié) :

1. **Filtre A « population ET intervention »** (`picoc_rule_decisions`) : A n'inclut que si un terme de population
   ET un terme d'intervention du PICOC apparaissent, en mots entiers, sans accents ni casse (« GAN » n'est plus
   trouvé dans « organization »). Les termes d'inclusion explicites de l'utilisateur gardent leur effet (un seul
   suffit). Le prompt du LLM est inchangé (mêmes mots-clés indicatifs).
2. **L'abstention de A n'est pas un désaccord** (`llm_decides_alone`) : quand A n'a aucun signal (résumé présent,
   aucun conflit), l'analyse LLM tranche seule si elle est catégorique, sûre (confiance ≥ 0,80), ne demande pas
   d'humain et que sa citation a été retrouvée dans le titre ou le résumé. Tracé par `auto_rule = "llm_alone"`
   dans `screening_details.json`, compté dans `stats.llm_alone` et signalé dans le rapport (section 3).
   `--no-llm-alone` (`SLRConfig.llm_alone_threshold = None`) rétablit la règle du TD05.

Rejeu dans le vrai `screening_stage` avec les 40 réponses LLM enregistrées (`llm_responses.json`) :

| Configuration | Auto | dont LLM seul | Humain | Inclus auto | Exclus auto |
|---|---:|---:|---:|---:|---:|
| TD05 (avant PICOC) | 6/20 | 0 | 14/20 | 6 | 0 |
| PICOC dans le prompt seulement | 2/20 | 0 | 18/20 | 2 | 0 |
| PICOC prompt + LLM seul si A s'abstient | 9/20 | 7 | 11/20 | 2 | 7 |
| **PICOC complet (défaut)** | **15/20** | 14 | **5/20** | 2 | 13 |
| `--no-picoc` : TD05 + LLM seul | 13/20 | 7 | 7/20 | 6 | 7 |

Les 5 cas restants : 4 articles sans résumé et 1 vrai conflit (A trouve population et intervention, le LLM
exclut un article d'ordonnancement MRO). À la relecture, les 2 inclusions automatiques sont dans le sujet et les
13 exclusions sont hors sujet ou de la maintenance prédictive sans IA générative.

Limites : aucune décision humaine ne valide ces 15 décisions automatiques (jugement de relecture) ; 20 articles ;
quand A s'abstient, le double contrôle A + LLM est remplacé par le LLM seul, protégé par le seuil de confiance et
la citation vérifiée. À mesurer sur un nouveau run live et, dès qu'un humain arbitre des cas, avec
`screening_vs_human` (précision / rappel de l'analyse LLM).
