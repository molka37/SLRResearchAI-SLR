# Métriques du RAG : impact de chaque changement

Fichier régénéré par `python scripts/evaluate_rag.py --label "..."` à partir de `data/rag_benchmark/history.jsonl` (ne pas éditer à la main).

Banc : `data/rag_benchmark/benchmark.json` (2 textes intégraux + 4 résumés réels, RQ en français et en anglais, phrases-réponses annotées). Le LLM est remplacé par un oracle qui choisit la phrase annotée *si elle lui est présentée* : les chiffres mesurent ce qui limite le LLM en amont (découpage, retrieval, filtres, vérification). Aucun appel LLM ni réseau.

- **Couples trouvés** : couples (RQ, étude) ayant une réponse annotée, pour lesquels au moins une réponse figure parmi les phrases proposées au LLM.
- **MRR** : moyenne de 1/rang de la première réponse parmi ces phrases (0 si absente).
- **Réponses dans le contexte** : part des phrases annotées présentées au LLM.
- **Réponses entières dans un chunk / proposables** : pertes dues au découpage, puis aux filtres de phrases.

| Mesure | Réponses entières dans un chunk | Réponses proposables au LLM | Citation presque exacte → relecture | Citation d'un autre article → rejet | Couples trouvés (FR) | Couples trouvés (EN) | Couples texte intégral (FR) | Couples texte intégral (EN) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0. Référence (avant lot 1) (`2823262`) | 0.941 | 0.941 | 0.0 | — | 0.556 | 0.667 | 0.0 | 0.5 |
| 1a. BM25 (mots vides FR/EN, accents, racines), requête = RQ seule (`2823262`) | 0.941 | 0.941 | 0.0 | — | 0.667 | 0.667 | 0.5 | 0.5 |
| 1b. + multi-requête RRF (termes anglais du plan + facettes) (`2823262`) | 0.941 | 0.941 | 0.0 | — | 0.778 | 0.667 | 1.0 | 0.5 |
| 2a. Découpage en fenêtres de phrases entières (`2823262`) | 1.0 | 1.0 | 0.0 | — | 0.889 | 1.0 | 0.5 | 1.0 |
| 2b. + sections détectées et pondération (résultats ↑, bibliographie ↓) (`2823262`) | 1.0 | 1.0 | 0.0 | — | 1.0 | 1.0 | 1.0 | 1.0 |
| 3a. Facettes sur mots entiers, sans « % » ; décideur programmé en live (−1 appel LLM par couple) (`2823262`) | 1.0 | 1.0 | 0.0 | — | 1.0 | 1.0 | 1.0 | 1.0 |
| 3b. Jusqu'à 2 preuves par couple (1 appel) + dédoublonnage entre RQ (`2823262`) | 1.0 | 1.0 | 0.0 | — | 1.0 | 1.0 | 1.0 | 1.0 |
| 4. Vérification par fenêtre (relecture des quasi-citations) + filtre « [n] » assoupli (`2823262`) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| 5. Réparation quality→rag par nouvelle recherche (`2823262`) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| 6. Corrections issues des tests (titres « 4 A … », une seule phrase partagée) (`2823262`) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

| Mesure | MRR (FR) | MRR (EN) | Réponses dans le contexte (FR) | Réponses dans le contexte (EN) | Preuves oracle (EN) | Phrases réutilisées entre RQ (EN) | Contexte moyen, car. (EN) | Budget épuisé (EN) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0. Référence (avant lot 1) (`2823262`) | 0.18 | 0.235 | 0.389 | 0.444 | 6 | 0 | 2634 | 0.667 |
| 1a. BM25 (mots vides FR/EN, accents, racines), requête = RQ seule (`2823262`) | 0.205 | 0.254 | 0.5 | 0.5 | 6 | 0 | 2632 | 0.667 |
| 1b. + multi-requête RRF (termes anglais du plan + facettes) (`2823262`) | 0.262 | 0.254 | 0.556 | 0.5 | 6 | 0 | 2736 | 0.667 |
| 2a. Découpage en fenêtres de phrases entières (`2823262`) | 0.328 | 0.344 | 0.611 | 0.667 | 9 | 1 | 2304 | 0.667 |
| 2b. + sections détectées et pondération (résultats ↑, bibliographie ↓) (`2823262`) | 0.339 | 0.339 | 0.778 | 0.667 | 9 | 1 | 2230 | 0.667 |
| 3a. Facettes sur mots entiers, sans « % » ; décideur programmé en live (−1 appel LLM par couple) (`2823262`) | 0.339 | 0.339 | 0.778 | 0.667 | 9 | 1 | 2230 | 0.833 |
| 3b. Jusqu'à 2 preuves par couple (1 appel) + dédoublonnage entre RQ (`2823262`) | 0.339 | 0.339 | 0.778 | 0.667 | 11 | 1 | 2230 | 0.833 |
| 4. Vérification par fenêtre (relecture des quasi-citations) + filtre « [n] » assoupli (`2823262`) | 0.339 | 0.339 | 0.778 | 0.667 | 11 | 1 | 2230 | 0.833 |
| 5. Réparation quality→rag par nouvelle recherche (`2823262`) | 0.339 | 0.339 | 0.778 | 0.667 | 11 | 1 | — | 0.833 |
| 6. Corrections issues des tests (titres « 4 A … », une seule phrase partagée) (`2823262`) | 0.339 | 0.339 | 0.778 | 0.667 | 11 | 1 | 2230 | 0.833 |

| Mesure | Réparation quality→rag réussie (FR) | Réparation quality→rag réussie (EN) |
|---|---:|---:|
| 0. Référence (avant lot 1) (`2823262`) | 0.0 | 0.0 |
| 1a. BM25 (mots vides FR/EN, accents, racines), requête = RQ seule (`2823262`) | 0.0 | 0.0 |
| 1b. + multi-requête RRF (termes anglais du plan + facettes) (`2823262`) | 0.0 | 0.0 |
| 2a. Découpage en fenêtres de phrases entières (`2823262`) | 0.0 | 0.0 |
| 2b. + sections détectées et pondération (résultats ↑, bibliographie ↓) (`2823262`) | 0.0 | 0.0 |
| 3a. Facettes sur mots entiers, sans « % » ; décideur programmé en live (−1 appel LLM par couple) (`2823262`) | 0.0 | 0.0 |
| 3b. Jusqu'à 2 preuves par couple (1 appel) + dédoublonnage entre RQ (`2823262`) | 0.0 | 0.0 |
| 4. Vérification par fenêtre (relecture des quasi-citations) + filtre « [n] » assoupli (`2823262`) | 0.0 | 0.0 |
| 5. Réparation quality→rag par nouvelle recherche (`2823262`) | 0.75 | 0.75 |
| 6. Corrections issues des tests (titres « 4 A … », une seule phrase partagée) (`2823262`) | 0.75 | 0.75 |
