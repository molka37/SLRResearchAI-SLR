# Métriques du RAG : impact de chaque changement

Fichier régénéré par `python scripts/evaluate_rag.py --label "..."` à partir de `data/rag_benchmark/history.jsonl` (ne pas éditer à la main).

Banc : `data/rag_benchmark/benchmark.json` (2 textes intégraux + 4 résumés réels, RQ en français et en anglais, phrases-réponses annotées). Le LLM est remplacé par un oracle qui choisit la phrase annotée *si elle lui est présentée* : les chiffres mesurent ce qui limite le LLM en amont (découpage, retrieval, filtres, vérification). Aucun appel LLM ni réseau.

- **Couples trouvés** : couples (RQ, étude) ayant une réponse annotée, pour lesquels au moins une réponse figure parmi les phrases proposées au LLM.
- **MRR** : moyenne de 1/rang de la première réponse parmi ces phrases (0 si absente).
- **Réponses dans le contexte** : part des phrases annotées présentées au LLM (= rappel@k des phrases).
- **Précision du contexte@k** : passages du contexte contenant une réponse annotée ÷ passages envoyés au LLM (couples annotés seulement). C'est un indicateur du bruit envoyé au LLM, pas une note : un résumé ne fait qu'un passage (précision 1 dès qu'il répond), la valeur utile est celle des textes intégraux.
- **Réponses entières dans un chunk / proposables** : pertes dues au découpage, puis aux filtres de phrases.
- **Réponse au rang 1 / dans le top 3, MRR des chunks** (lot 2) : classement de la 1re recherche sur TOUS les chunks du document, sans limite de top-k (le top 3 est ce qui entre dans le contexte).
- **Temps du banc** : secondes de calcul pour la langue (CPU, cache des vecteurs compris).
- **Sondes** (lot 2) : 10 questions sur les 2 textes intégraux (36 et 67 chunks), posées telles quelles en FR ou en EN, sans les termes anglais du plan : elles mesurent la recherche « par le sens ».

| Mesure | Sondes : rang 1 (FR) | Sondes : rang 1 (EN) | Sondes : top 3 (FR) | Sondes : top 3 (EN) | Sondes : MRR chunks (FR) | Sondes : MRR chunks (EN) | Sondes : trouvées (FR) | Sondes : trouvées (EN) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0. Référence (avant lot 1) (`2823262`) | — | — | — | — | — | — | — | — |
| 1a. BM25 (mots vides FR/EN, accents, racines), requête = RQ seule (`2823262`) | — | — | — | — | — | — | — | — |
| 1b. + multi-requête RRF (termes anglais du plan + facettes) (`2823262`) | — | — | — | — | — | — | — | — |
| 2a. Découpage en fenêtres de phrases entières (`2823262`) | — | — | — | — | — | — | — | — |
| 2b. + sections détectées et pondération (résultats ↑, bibliographie ↓) (`2823262`) | — | — | — | — | — | — | — | — |
| 3a. Facettes sur mots entiers, sans « % » ; décideur programmé en live (−1 appel LLM par couple) (`2823262`) | — | — | — | — | — | — | — | — |
| 3b. Jusqu'à 2 preuves par couple (1 appel) + dédoublonnage entre RQ (`2823262`) | — | — | — | — | — | — | — | — |
| 4. Vérification par fenêtre (relecture des quasi-citations) + filtre « [n] » assoupli (`2823262`) | — | — | — | — | — | — | — | — |
| 5. Réparation quality→rag par nouvelle recherche (`2823262`) | — | — | — | — | — | — | — | — |
| 6. Corrections issues des tests (titres « 4 A … », une seule phrase partagée) (`2823262`) | — | — | — | — | — | — | — | — |
| 7. Référence du lot 2 (configuration du lot 1, sondes ajoutées) (`ccdf65b`, hachage · bm25) | 0.2 | 0.4 | 0.5 | 0.5 | 0.365 | 0.527 | 0.6 | 0.5 |
| 8. Embeddings denses multilingues (outil semantic, 2e recherche) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · bm25) | 0.2 | 0.4 | 0.5 | 0.5 | 0.365 | 0.527 | 0.6 | 0.5 |
| 9. Recherche hybride BM25 + dense (RRF) dès la 1re recherche (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride) | 0.3 | 0.5 | 0.6 | 0.5 | 0.463 | 0.576 | 0.6 | 0.5 |
| 10. Poids de section adouci (force 0,25) : il écrasait le classement RRF (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25) | 0.3 | 0.6 | 0.9 | 0.8 | 0.581 | 0.738 | 0.9 | 0.8 |
| 11. Mémoire de l'agent 6 chunks (la 2e recherche évinçait la réponse) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25 · mémoire 6) | 0.3 | 0.6 | 0.9 | 0.8 | 0.581 | 0.738 | 0.9 | 0.8 |
| 12. Diversité MMR (λ = 0,7) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | 0.3 | 0.6 | 0.9 | 0.8 | 0.581 | 0.738 | 1.0 | 0.9 |
| Repli sans modèle : BM25 + sections 0,25 + mémoire 6 (hachage) (`ccdf65b`, hachage · bm25+sections×0.25 · mémoire 6) | 0.3 | 0.8 | 0.6 | 0.9 | 0.457 | 0.87 | 0.7 | 0.9 |
| 13. + reranking bge-reranker-v2-m3 (mesuré, optionnel : coût CPU) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@12+mmr0.7+sections×0.25 · mémoire 6) | 0.9 | 0.7 | 1.0 | 0.9 | 0.95 | 0.82 | 1.0 | 0.9 |
| 14. Configuration live du lot 2 (+ titres en capitales retirés des citations) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | 0.3 | 0.6 | 0.9 | 0.8 | 0.581 | 0.738 | 1.0 | 0.9 |
| 15. Chunks de 2 000 caractères (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.4 | 0.7 | 0.9 | 0.9 | 0.67 | 0.803 | 0.9 | 0.9 |
| 16. Reranking sur 5 candidats, cache froid (configuration live finale) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.9 | 0.8 | 1.0 | 1.0 | 0.95 | 0.9 | 1.0 | 1.0 |
| 17. Précision du contexte@k et précision/rappel des preuves réelles (configuration live finale) (`1d68887`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.9 | 0.8 | 1.0 | 1.0 | 0.95 | 0.9 | 1.0 | 1.0 |
| 18. Sécurité : phrases contenant une consigne au modèle écartées des candidats (`5cf3109`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.9 | 0.8 | 1.0 | 1.0 | 0.95 | 0.9 | 1.0 | 1.0 |
| 19. Prompt d'extraction : réponses partielles sur l'aspect demandé acceptées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.9 | 0.8 | 1.0 | 1.0 | 0.95 | 0.9 | 1.0 | 1.0 |
| 20. 2e phrase réservée aux résultats/conclusions ; citations auteur-année qui rapportent un autre travail écartées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.9 | 0.8 | 1.0 | 1.0 | 0.95 | 0.9 | 1.0 | 1.0 |
| 21. Phrase déjà retenue pour une autre RQ : masquée et redemandée une fois, sinon couple sans preuve (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.9 | 0.8 | 1.0 | 1.0 | 0.95 | 0.9 | 1.0 | 1.0 |
| 22. Phrase déjà retenue : masquée et redemandée une fois, phrase partagée gardée en dernier recours (version retenue) (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.9 | 0.8 | 1.0 | 1.0 | 0.95 | 0.9 | 1.0 | 1.0 |
| 23. Temps du RAG : verrou d'inférence commun, tous les cœurs, phrases dédoublonnées, pas de reranking à 1 candidat (résultats identiques) (`f5bcb5b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.9 | 0.8 | 1.0 | 1.0 | 0.95 | 0.9 | 1.0 | 1.0 |

| Mesure | Sondes : temps FR (s) | Réponse au rang 1 (FR) | Réponse au rang 1 (EN) | Réponse dans le top 3 (FR) | Réponse dans le top 3 (EN) | MRR des chunks (FR) | MRR des chunks (EN) | Temps du banc EN (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0. Référence (avant lot 1) (`2823262`) | — | — | — | — | — | — | — | — |
| 1a. BM25 (mots vides FR/EN, accents, racines), requête = RQ seule (`2823262`) | — | — | — | — | — | — | — | — |
| 1b. + multi-requête RRF (termes anglais du plan + facettes) (`2823262`) | — | — | — | — | — | — | — | — |
| 2a. Découpage en fenêtres de phrases entières (`2823262`) | — | — | — | — | — | — | — | — |
| 2b. + sections détectées et pondération (résultats ↑, bibliographie ↓) (`2823262`) | — | — | — | — | — | — | — | — |
| 3a. Facettes sur mots entiers, sans « % » ; décideur programmé en live (−1 appel LLM par couple) (`2823262`) | — | — | — | — | — | — | — | — |
| 3b. Jusqu'à 2 preuves par couple (1 appel) + dédoublonnage entre RQ (`2823262`) | — | — | — | — | — | — | — | — |
| 4. Vérification par fenêtre (relecture des quasi-citations) + filtre « [n] » assoupli (`2823262`) | — | — | — | — | — | — | — | — |
| 5. Réparation quality→rag par nouvelle recherche (`2823262`) | — | — | — | — | — | — | — | — |
| 6. Corrections issues des tests (titres « 4 A … », une seule phrase partagée) (`2823262`) | — | — | — | — | — | — | — | — |
| 7. Référence du lot 2 (configuration du lot 1, sondes ajoutées) (`ccdf65b`, hachage · bm25) | 0.8 | 0.889 | 0.889 | 1.0 | 1.0 | 0.926 | 0.926 | 0.4 |
| 8. Embeddings denses multilingues (outil semantic, 2e recherche) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · bm25) | 8.5 | 0.889 | 0.889 | 1.0 | 1.0 | 0.926 | 0.926 | 0.3 |
| 9. Recherche hybride BM25 + dense (RRF) dès la 1re recherche (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride) | 1.1 | 0.778 | 0.778 | 0.889 | 0.889 | 0.847 | 0.846 | 1.1 |
| 10. Poids de section adouci (force 0,25) : il écrasait le classement RRF (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25) | 3.1 | 0.667 | 0.667 | 0.889 | 1.0 | 0.796 | 0.815 | 1.2 |
| 11. Mémoire de l'agent 6 chunks (la 2e recherche évinçait la réponse) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25 · mémoire 6) | 2.6 | 0.667 | 0.667 | 0.889 | 1.0 | 0.796 | 0.815 | 1.1 |
| 12. Diversité MMR (λ = 0,7) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | 2.8 | 0.667 | 0.667 | 0.889 | 1.0 | 0.796 | 0.815 | 1.2 |
| Repli sans modèle : BM25 + sections 0,25 + mémoire 6 (hachage) (`ccdf65b`, hachage · bm25+sections×0.25 · mémoire 6) | 0.9 | 0.889 | 0.889 | 1.0 | 1.0 | 0.926 | 0.926 | 0.4 |
| 13. + reranking bge-reranker-v2-m3 (mesuré, optionnel : coût CPU) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@12+mmr0.7+sections×0.25 · mémoire 6) | 2.6 | 0.889 | 0.889 | 0.889 | 0.889 | 0.897 | 0.901 | 1.1 |
| 14. Configuration live du lot 2 (+ titres en capitales retirés des citations) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | 2.6 | 0.667 | 0.667 | 0.889 | 1.0 | 0.796 | 0.815 | 1.2 |
| 15. Chunks de 2 000 caractères (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 2.3 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.2 |
| 16. Reranking sur 5 candidats, cache froid (configuration live finale) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 188 | 0.889 | 0.889 | 1.0 | 1.0 | 0.926 | 0.944 | 78 |
| 17. Précision du contexte@k et précision/rappel des preuves réelles (configuration live finale) (`1d68887`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 2.6 | 0.889 | 0.889 | 1.0 | 1.0 | 0.926 | 0.944 | 1.4 |
| 18. Sécurité : phrases contenant une consigne au modèle écartées des candidats (`5cf3109`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 4.4 | 0.889 | 0.889 | 1.0 | 1.0 | 0.926 | 0.944 | 2.5 |
| 19. Prompt d'extraction : réponses partielles sur l'aspect demandé acceptées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 206 | 0.889 | 0.889 | 1.0 | 1.0 | 0.926 | 0.944 | 103 |
| 20. 2e phrase réservée aux résultats/conclusions ; citations auteur-année qui rapportent un autre travail écartées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 2.2 | 0.889 | 0.889 | 1.0 | 1.0 | 0.926 | 0.944 | 1.2 |
| 21. Phrase déjà retenue pour une autre RQ : masquée et redemandée une fois, sinon couple sans preuve (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 2.2 | 0.889 | 0.889 | 1.0 | 1.0 | 0.926 | 0.944 | 1.2 |
| 22. Phrase déjà retenue : masquée et redemandée une fois, phrase partagée gardée en dernier recours (version retenue) (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 2.2 | 0.889 | 0.889 | 1.0 | 1.0 | 0.926 | 0.944 | 1.2 |
| 23. Temps du RAG : verrou d'inférence commun, tous les cœurs, phrases dédoublonnées, pas de reranking à 1 candidat (résultats identiques) (`f5bcb5b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 2.3 | 0.889 | 0.889 | 1.0 | 1.0 | 0.926 | 0.944 | 1.3 |

| Mesure | Paires rerankées, preuves RQ (FR) | Temps reranker, preuves RQ (FR, s) | Temps reranker, sondes (FR, s) | Contexte moyen (EN, car.) | Réponses entières dans un chunk | Réponses proposables au LLM | Citation presque exacte → relecture | Citation d'un autre article → rejet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0. Référence (avant lot 1) (`2823262`) | — | — | — | 2634 | 0.941 | 0.941 | 0.0 | — |
| 1a. BM25 (mots vides FR/EN, accents, racines), requête = RQ seule (`2823262`) | — | — | — | 2632 | 0.941 | 0.941 | 0.0 | — |
| 1b. + multi-requête RRF (termes anglais du plan + facettes) (`2823262`) | — | — | — | 2736 | 0.941 | 0.941 | 0.0 | — |
| 2a. Découpage en fenêtres de phrases entières (`2823262`) | — | — | — | 2304 | 1.0 | 1.0 | 0.0 | — |
| 2b. + sections détectées et pondération (résultats ↑, bibliographie ↓) (`2823262`) | — | — | — | 2230 | 1.0 | 1.0 | 0.0 | — |
| 3a. Facettes sur mots entiers, sans « % » ; décideur programmé en live (−1 appel LLM par couple) (`2823262`) | — | — | — | 2230 | 1.0 | 1.0 | 0.0 | — |
| 3b. Jusqu'à 2 preuves par couple (1 appel) + dédoublonnage entre RQ (`2823262`) | — | — | — | 2230 | 1.0 | 1.0 | 0.0 | — |
| 4. Vérification par fenêtre (relecture des quasi-citations) + filtre « [n] » assoupli (`2823262`) | — | — | — | 2230 | 1.0 | 1.0 | 1.0 | 1.0 |
| 5. Réparation quality→rag par nouvelle recherche (`2823262`) | — | — | — | — | 1.0 | 1.0 | 1.0 | 1.0 |
| 6. Corrections issues des tests (titres « 4 A … », une seule phrase partagée) (`2823262`) | — | — | — | 2230 | 1.0 | 1.0 | 1.0 | 1.0 |
| 7. Référence du lot 2 (configuration du lot 1, sondes ajoutées) (`ccdf65b`, hachage · bm25) | — | — | — | 2230 | 1.0 | 1.0 | 1.0 | 1.0 |
| 8. Embeddings denses multilingues (outil semantic, 2e recherche) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · bm25) | — | — | — | 2305 | 1.0 | 1.0 | 1.0 | 1.0 |
| 9. Recherche hybride BM25 + dense (RRF) dès la 1re recherche (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride) | — | — | — | 2344 | 1.0 | 1.0 | 1.0 | 1.0 |
| 10. Poids de section adouci (force 0,25) : il écrasait le classement RRF (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25) | — | — | — | 2310 | 1.0 | 1.0 | 1.0 | 1.0 |
| 11. Mémoire de l'agent 6 chunks (la 2e recherche évinçait la réponse) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25 · mémoire 6) | — | — | — | 2676 | 1.0 | 1.0 | 1.0 | 1.0 |
| 12. Diversité MMR (λ = 0,7) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | — | — | — | 2676 | 1.0 | 1.0 | 1.0 | 1.0 |
| Repli sans modèle : BM25 + sections 0,25 + mémoire 6 (hachage) (`ccdf65b`, hachage · bm25+sections×0.25 · mémoire 6) | — | — | — | 2676 | 1.0 | 1.0 | 1.0 | 1.0 |
| 13. + reranking bge-reranker-v2-m3 (mesuré, optionnel : coût CPU) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@12+mmr0.7+sections×0.25 · mémoire 6) | — | — | — | 2314 | 1.0 | 1.0 | 1.0 | 1.0 |
| 14. Configuration live du lot 2 (+ titres en capitales retirés des citations) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | — | — | — | 2676 | 1.0 | 1.0 | 1.0 | 1.0 |
| 15. Chunks de 2 000 caractères (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | — | — | — | 3962 | 1.0 | 1.0 | 1.0 | 1.0 |
| 16. Reranking sur 5 candidats, cache froid (configuration live finale) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 51 | 91 | 184 | 3142 | 1.0 | 1.0 | 1.0 | 1.0 |
| 17. Précision du contexte@k et précision/rappel des preuves réelles (configuration live finale) (`1d68887`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0 | 0.0 | 0.0 | 3142 | 1.0 | 1.0 | 1.0 | 1.0 |
| 18. Sécurité : phrases contenant une consigne au modèle écartées des candidats (`5cf3109`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0 | 0.0 | 0.0 | 3142 | 1.0 | 1.0 | 1.0 | 1.0 |
| 19. Prompt d'extraction : réponses partielles sur l'aspect demandé acceptées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 51 | 125 | 202 | 3142 | 1.0 | 1.0 | 1.0 | 1.0 |
| 20. 2e phrase réservée aux résultats/conclusions ; citations auteur-année qui rapportent un autre travail écartées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0 | 0.0 | 0.0 | 3142 | 1.0 | 1.0 | 1.0 | 1.0 |
| 21. Phrase déjà retenue pour une autre RQ : masquée et redemandée une fois, sinon couple sans preuve (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0 | 0.0 | 0.0 | 3038 | 1.0 | 1.0 | 1.0 | 1.0 |
| 22. Phrase déjà retenue : masquée et redemandée une fois, phrase partagée gardée en dernier recours (version retenue) (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0 | 0.0 | 0.0 | 3038 | 1.0 | 1.0 | 1.0 | 1.0 |
| 23. Temps du RAG : verrou d'inférence commun, tous les cœurs, phrases dédoublonnées, pas de reranking à 1 candidat (résultats identiques) (`f5bcb5b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0 | 0.3 | 0.1 | 3038 | 1.0 | 1.0 | 1.0 | 1.0 |

| Mesure | Couples trouvés (FR) | Couples trouvés (EN) | Couples texte intégral (FR) | Couples texte intégral (EN) | MRR (FR) | MRR (EN) | Réponses dans le contexte (FR) | Réponses dans le contexte (EN) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0. Référence (avant lot 1) (`2823262`) | 0.556 | 0.667 | 0.0 | 0.5 | 0.18 | 0.235 | 0.389 | 0.444 |
| 1a. BM25 (mots vides FR/EN, accents, racines), requête = RQ seule (`2823262`) | 0.667 | 0.667 | 0.5 | 0.5 | 0.205 | 0.254 | 0.5 | 0.5 |
| 1b. + multi-requête RRF (termes anglais du plan + facettes) (`2823262`) | 0.778 | 0.667 | 1.0 | 0.5 | 0.262 | 0.254 | 0.556 | 0.5 |
| 2a. Découpage en fenêtres de phrases entières (`2823262`) | 0.889 | 1.0 | 0.5 | 1.0 | 0.328 | 0.344 | 0.611 | 0.667 |
| 2b. + sections détectées et pondération (résultats ↑, bibliographie ↓) (`2823262`) | 1.0 | 1.0 | 1.0 | 1.0 | 0.339 | 0.339 | 0.778 | 0.667 |
| 3a. Facettes sur mots entiers, sans « % » ; décideur programmé en live (−1 appel LLM par couple) (`2823262`) | 1.0 | 1.0 | 1.0 | 1.0 | 0.339 | 0.339 | 0.778 | 0.667 |
| 3b. Jusqu'à 2 preuves par couple (1 appel) + dédoublonnage entre RQ (`2823262`) | 1.0 | 1.0 | 1.0 | 1.0 | 0.339 | 0.339 | 0.778 | 0.667 |
| 4. Vérification par fenêtre (relecture des quasi-citations) + filtre « [n] » assoupli (`2823262`) | 1.0 | 1.0 | 1.0 | 1.0 | 0.339 | 0.339 | 0.778 | 0.667 |
| 5. Réparation quality→rag par nouvelle recherche (`2823262`) | 1.0 | 1.0 | 1.0 | 1.0 | 0.339 | 0.339 | 0.778 | 0.667 |
| 6. Corrections issues des tests (titres « 4 A … », une seule phrase partagée) (`2823262`) | 1.0 | 1.0 | 1.0 | 1.0 | 0.339 | 0.339 | 0.778 | 0.667 |
| 7. Référence du lot 2 (configuration du lot 1, sondes ajoutées) (`ccdf65b`, hachage · bm25) | 1.0 | 1.0 | 1.0 | 1.0 | 0.339 | 0.339 | 0.778 | 0.667 |
| 8. Embeddings denses multilingues (outil semantic, 2e recherche) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · bm25) | 0.889 | 0.889 | 0.5 | 0.5 | 0.328 | 0.328 | 0.722 | 0.611 |
| 9. Recherche hybride BM25 + dense (RRF) dès la 1re recherche (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride) | 0.889 | 0.889 | 0.5 | 0.5 | 0.286 | 0.286 | 0.611 | 0.722 |
| 10. Poids de section adouci (force 0,25) : il écrasait le classement RRF (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25) | 0.889 | 0.889 | 0.5 | 0.5 | 0.285 | 0.285 | 0.667 | 0.667 |
| 11. Mémoire de l'agent 6 chunks (la 2e recherche évinçait la réponse) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25 · mémoire 6) | 0.889 | 1.0 | 0.5 | 1.0 | 0.285 | 0.292 | 0.667 | 0.722 |
| 12. Diversité MMR (λ = 0,7) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | 0.889 | 1.0 | 0.5 | 1.0 | 0.285 | 0.292 | 0.667 | 0.722 |
| Repli sans modèle : BM25 + sections 0,25 + mémoire 6 (hachage) (`ccdf65b`, hachage · bm25+sections×0.25 · mémoire 6) | 1.0 | 1.0 | 1.0 | 1.0 | 0.339 | 0.339 | 0.667 | 0.667 |
| 13. + reranking bge-reranker-v2-m3 (mesuré, optionnel : coût CPU) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@12+mmr0.7+sections×0.25 · mémoire 6) | 0.889 | 0.889 | 0.5 | 0.5 | 0.343 | 0.328 | 0.611 | 0.611 |
| 14. Configuration live du lot 2 (+ titres en capitales retirés des citations) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | 0.889 | 1.0 | 0.5 | 1.0 | 0.285 | 0.292 | 0.667 | 0.722 |
| 15. Chunks de 2 000 caractères (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 1.0 | 1.0 | 1.0 | 1.0 | 0.352 | 0.352 | 0.889 | 1.0 |
| 16. Reranking sur 5 candidats, cache froid (configuration live finale) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 1.0 | 1.0 | 1.0 | 1.0 | 0.291 | 0.295 | 0.833 | 0.889 |
| 17. Précision du contexte@k et précision/rappel des preuves réelles (configuration live finale) (`1d68887`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 1.0 | 1.0 | 1.0 | 1.0 | 0.291 | 0.295 | 0.833 | 0.889 |
| 18. Sécurité : phrases contenant une consigne au modèle écartées des candidats (`5cf3109`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 1.0 | 1.0 | 1.0 | 1.0 | 0.291 | 0.295 | 0.833 | 0.889 |
| 19. Prompt d'extraction : réponses partielles sur l'aspect demandé acceptées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 1.0 | 1.0 | 1.0 | 1.0 | 0.291 | 0.295 | 0.833 | 0.889 |
| 20. 2e phrase réservée aux résultats/conclusions ; citations auteur-année qui rapportent un autre travail écartées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 1.0 | 1.0 | 1.0 | 1.0 | 0.291 | 0.295 | 0.833 | 0.889 |
| 21. Phrase déjà retenue pour une autre RQ : masquée et redemandée une fois, sinon couple sans preuve (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 1.0 | 1.0 | 1.0 | 1.0 | 0.291 | 0.295 | 0.789 | 0.842 |
| 22. Phrase déjà retenue : masquée et redemandée une fois, phrase partagée gardée en dernier recours (version retenue) (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 1.0 | 1.0 | 1.0 | 1.0 | 0.291 | 0.295 | 0.789 | 0.842 |
| 23. Temps du RAG : verrou d'inférence commun, tous les cœurs, phrases dédoublonnées, pas de reranking à 1 candidat (résultats identiques) (`f5bcb5b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 1.0 | 1.0 | 1.0 | 1.0 | 0.291 | 0.295 | 0.789 | 0.842 |

| Mesure | Précision du contexte@k (FR) | Précision du contexte@k (EN) | Précision du contexte@k, textes intégraux (FR) | Précision du contexte@k, textes intégraux (EN) | Passages par contexte (EN) | Passages par contexte, textes intégraux (EN) | Preuves oracle (EN) | Phrases réutilisées entre RQ (EN) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0. Référence (avant lot 1) (`2823262`) | — | — | — | — | — | — | 6 | 0 |
| 1a. BM25 (mots vides FR/EN, accents, racines), requête = RQ seule (`2823262`) | — | — | — | — | — | — | 6 | 0 |
| 1b. + multi-requête RRF (termes anglais du plan + facettes) (`2823262`) | — | — | — | — | — | — | 6 | 0 |
| 2a. Découpage en fenêtres de phrases entières (`2823262`) | — | — | — | — | — | — | 9 | 1 |
| 2b. + sections détectées et pondération (résultats ↑, bibliographie ↓) (`2823262`) | — | — | — | — | — | — | 9 | 1 |
| 3a. Facettes sur mots entiers, sans « % » ; décideur programmé en live (−1 appel LLM par couple) (`2823262`) | — | — | — | — | — | — | 9 | 1 |
| 3b. Jusqu'à 2 preuves par couple (1 appel) + dédoublonnage entre RQ (`2823262`) | — | — | — | — | — | — | 11 | 1 |
| 4. Vérification par fenêtre (relecture des quasi-citations) + filtre « [n] » assoupli (`2823262`) | — | — | — | — | — | — | 11 | 1 |
| 5. Réparation quality→rag par nouvelle recherche (`2823262`) | — | — | — | — | — | — | 11 | 1 |
| 6. Corrections issues des tests (titres « 4 A … », une seule phrase partagée) (`2823262`) | — | — | — | — | — | — | 11 | 1 |
| 7. Référence du lot 2 (configuration du lot 1, sondes ajoutées) (`ccdf65b`, hachage · bm25) | — | — | — | — | — | — | 11 | 1 |
| 8. Embeddings denses multilingues (outil semantic, 2e recherche) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · bm25) | — | — | — | — | — | — | 10 | 1 |
| 9. Recherche hybride BM25 + dense (RRF) dès la 1re recherche (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride) | — | — | — | — | — | — | 10 | 1 |
| 10. Poids de section adouci (force 0,25) : il écrasait le classement RRF (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25) | — | — | — | — | — | — | 10 | 1 |
| 11. Mémoire de l'agent 6 chunks (la 2e recherche évinçait la réponse) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25 · mémoire 6) | — | — | — | — | — | — | 11 | 1 |
| 12. Diversité MMR (λ = 0,7) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | — | — | — | — | — | — | 11 | 1 |
| Repli sans modèle : BM25 + sections 0,25 + mémoire 6 (hachage) (`ccdf65b`, hachage · bm25+sections×0.25 · mémoire 6) | — | — | — | — | — | — | 11 | 1 |
| 13. + reranking bge-reranker-v2-m3 (mesuré, optionnel : coût CPU) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@12+mmr0.7+sections×0.25 · mémoire 6) | — | — | — | — | — | — | 10 | 1 |
| 14. Configuration live du lot 2 (+ titres en capitales retirés des citations) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | — | — | — | — | — | — | 11 | 1 |
| 15. Chunks de 2 000 caractères (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | — | — | — | — | — | — | 12 | 1 |
| 16. Reranking sur 5 candidats, cache froid (configuration live finale) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | — | — | — | — | — | — | 12 | 1 |
| 17. Précision du contexte@k et précision/rappel des preuves réelles (configuration live finale) (`1d68887`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.733 | 0.786 | 0.5 | 0.571 | 1.889 | 3.5 | 12 | 1 |
| 18. Sécurité : phrases contenant une consigne au modèle écartées des candidats (`5cf3109`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.733 | 0.786 | 0.5 | 0.571 | 1.889 | 3.5 | 12 | 1 |
| 19. Prompt d'extraction : réponses partielles sur l'aspect demandé acceptées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.733 | 0.786 | 0.5 | 0.571 | 1.889 | 3.5 | 12 | 1 |
| 20. 2e phrase réservée aux résultats/conclusions ; citations auteur-année qui rapportent un autre travail écartées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.733 | 0.786 | 0.5 | 0.571 | 1.889 | 3.5 | 12 | 1 |
| 21. Phrase déjà retenue pour une autre RQ : masquée et redemandée une fois, sinon couple sans preuve (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.688 | 0.733 | 0.5 | 0.571 | 1.842 | 3.5 | 11 | 0 |
| 22. Phrase déjà retenue : masquée et redemandée une fois, phrase partagée gardée en dernier recours (version retenue) (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.688 | 0.733 | 0.5 | 0.571 | 1.842 | 3.5 | 12 | 1 |
| 23. Temps du RAG : verrou d'inférence commun, tous les cœurs, phrases dédoublonnées, pas de reranking à 1 candidat (résultats identiques) (`f5bcb5b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 0.688 | 0.733 | 0.5 | 0.571 | 1.842 | 3.5 | 12 | 1 |

| Mesure | Contexte moyen, car. (EN) | Budget épuisé (EN) | Réparation quality→rag réussie (FR) | Réparation quality→rag réussie (EN) |
|---|---:|---:|---:|---:|
| 0. Référence (avant lot 1) (`2823262`) | 2634 | 0.667 | 0.0 | 0.0 |
| 1a. BM25 (mots vides FR/EN, accents, racines), requête = RQ seule (`2823262`) | 2632 | 0.667 | 0.0 | 0.0 |
| 1b. + multi-requête RRF (termes anglais du plan + facettes) (`2823262`) | 2736 | 0.667 | 0.0 | 0.0 |
| 2a. Découpage en fenêtres de phrases entières (`2823262`) | 2304 | 0.667 | 0.0 | 0.0 |
| 2b. + sections détectées et pondération (résultats ↑, bibliographie ↓) (`2823262`) | 2230 | 0.667 | 0.0 | 0.0 |
| 3a. Facettes sur mots entiers, sans « % » ; décideur programmé en live (−1 appel LLM par couple) (`2823262`) | 2230 | 0.833 | 0.0 | 0.0 |
| 3b. Jusqu'à 2 preuves par couple (1 appel) + dédoublonnage entre RQ (`2823262`) | 2230 | 0.833 | 0.0 | 0.0 |
| 4. Vérification par fenêtre (relecture des quasi-citations) + filtre « [n] » assoupli (`2823262`) | 2230 | 0.833 | 0.0 | 0.0 |
| 5. Réparation quality→rag par nouvelle recherche (`2823262`) | — | 0.833 | 0.75 | 0.75 |
| 6. Corrections issues des tests (titres « 4 A … », une seule phrase partagée) (`2823262`) | 2230 | 0.833 | 0.75 | 0.75 |
| 7. Référence du lot 2 (configuration du lot 1, sondes ajoutées) (`ccdf65b`, hachage · bm25) | 2230 | 0.833 | 0.75 | 0.75 |
| 8. Embeddings denses multilingues (outil semantic, 2e recherche) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · bm25) | 2305 | 0.833 | 1.0 | 1.0 |
| 9. Recherche hybride BM25 + dense (RRF) dès la 1re recherche (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride) | 2344 | 0.833 | 1.0 | 1.0 |
| 10. Poids de section adouci (force 0,25) : il écrasait le classement RRF (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25) | 2310 | 0.833 | 1.0 | 1.0 |
| 11. Mémoire de l'agent 6 chunks (la 2e recherche évinçait la réponse) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+sections×0.25 · mémoire 6) | 2676 | 0.833 | 1.0 | 0.75 |
| 12. Diversité MMR (λ = 0,7) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | 2676 | 0.833 | 1.0 | 0.75 |
| Repli sans modèle : BM25 + sections 0,25 + mémoire 6 (hachage) (`ccdf65b`, hachage · bm25+sections×0.25 · mémoire 6) | 2676 | 0.833 | 0.25 | 0.25 |
| 13. + reranking bge-reranker-v2-m3 (mesuré, optionnel : coût CPU) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@12+mmr0.7+sections×0.25 · mémoire 6) | 2314 | 0.833 | 0.333 | 1.0 |
| 14. Configuration live du lot 2 (+ titres en capitales retirés des citations) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6) | 2676 | 0.833 | 1.0 | 0.75 |
| 15. Chunks de 2 000 caractères (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 3962 | 0.833 | 1.0 | 1.0 |
| 16. Reranking sur 5 candidats, cache froid (configuration live finale) (`ccdf65b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 3142 | 0.833 | 1.0 | 1.0 |
| 17. Précision du contexte@k et précision/rappel des preuves réelles (configuration live finale) (`1d68887`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 3142 | 0.833 | 1.0 | 1.0 |
| 18. Sécurité : phrases contenant une consigne au modèle écartées des candidats (`5cf3109`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 3142 | 0.833 | 1.0 | 1.0 |
| 19. Prompt d'extraction : réponses partielles sur l'aspect demandé acceptées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 3142 | 0.833 | 1.0 | 1.0 |
| 20. 2e phrase réservée aux résultats/conclusions ; citations auteur-année qui rapportent un autre travail écartées (`0926009`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 3142 | 0.833 | 1.0 | 1.0 |
| 21. Phrase déjà retenue pour une autre RQ : masquée et redemandée une fois, sinon couple sans preuve (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 3038 | 0.833 | 1.0 | 1.0 |
| 22. Phrase déjà retenue : masquée et redemandée une fois, phrase partagée gardée en dernier recours (version retenue) (`928e4a7`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 3038 | 0.833 | 1.0 | 1.0 |
| 23. Temps du RAG : verrou d'inférence commun, tous les cœurs, phrases dédoublonnées, pas de reranking à 1 candidat (résultats identiques) (`f5bcb5b`, paraphrase-multilingual-mpnet-base-v2 · hybride+rerank@5+mmr0.7+sections×0.25 · mémoire 6 · chunks 2000) | 3038 | 0.833 | 1.0 | 1.0 |

## Preuves réelles : précision, rappel et abstentions (rejeux avec le LLM)

Calculé à partir des rejeux réels de `scripts/replay_rag.py` (`data/rag_benchmark/live_checks/`) : le banc à oracle ne peut pas mesurer la précision des preuves, puisque l'oracle choisit toujours la phrase annotée. Couples évalués : 3 RQ × 6 études = 18, dont 9 avec une réponse annotée et 9 sans. **Effectifs très petits** : un couple annoté pèse 0,11 ; chaque taux est suivi de k/n et d'un intervalle de confiance à 95 % (Wilson). Les écarts entre lignes restent souvent dans ces intervalles.

- **Précision stricte** : preuves contenant une phrase annotée ÷ preuves retenues.
- **Précision relâchée (juge LLM)** : preuves non jugées hors sujet par le juge de pertinence. Proxy : une phrase non annotée peut être une bonne preuve, mais seule une validation humaine (`human_valid`) le confirmerait ; elle n'a pas encore été faite.
- **Rappel par couple** : couples annotés recevant au moins une preuve (quelle qu'elle soit), puis au moins une preuve conforme (= rappel de la matrice).
- **Abstentions correctes** (spécificité) : couples sans réponse annotée laissés sans preuve.
- **VP / FP / FN / VN** par couple : VP = preuve conforme ; FP = preuve sur un couple sans réponse, ou preuves toutes non conformes ; FN = abstention alors qu'une réponse existe ; VN = abstention correcte. Précision par couple = VP ÷ (VP + FP) ; F1 avec le rappel strict.

| Rejeu | Preuves | Précision stricte | Précision relâchée (juge LLM) | Rappel par couple (≥ 1 preuve) | Rappel par couple (preuve conforme) | Abstentions correctes | VP / FP / FN / VN | Précision par couple | F1 |
|---|---:|---|---|---|---|---|---|---|---:|
| `2026-11-27.json` — avant (preuves du run) | 4 | 0,50 (2/4 ; IC95 0,15–0,85) | 0,50 (2/4 ; IC95 0,15–0,85) | 0,44 (4/9 ; IC95 0,19–0,73) | 0,22 (2/9 ; IC95 0,06–0,55) | 1,00 (9/9 ; IC95 0,70–1,00) | 2 / 2 / 5 / 9 | 0,50 (2/4 ; IC95 0,15–0,85) | 0,31 |
| `2026-11-27.json` — après, tirage 1 (lot 1, BM25) | 7 | 0,86 (6/7 ; IC95 0,49–0,97) | 0,71 (5/7 ; IC95 0,36–0,92) | 0,56 (5/9 ; IC95 0,27–0,81) | 0,44 (4/9 ; IC95 0,19–0,73) | 1,00 (9/9 ; IC95 0,70–1,00) | 4 / 1 / 4 / 9 | 0,80 (4/5 ; IC95 0,38–0,96) | 0,57 |
| `2026-11-27.json` — après, tirage 2 (lot 1, BM25) | 7 | 0,71 (5/7 ; IC95 0,36–0,92) | 0,71 (5/7 ; IC95 0,36–0,92) | 0,44 (4/9 ; IC95 0,19–0,73) | 0,44 (4/9 ; IC95 0,19–0,73) | 1,00 (9/9 ; IC95 0,70–1,00) | 4 / 0 / 5 / 9 | 1,00 (4/4 ; IC95 0,51–1,00) | 0,61 |
| `2026-11-29-lot2.json` — après (hybride+mmr0.7+sections×0.25) | 7 | 0,71 (5/7 ; IC95 0,36–0,92) | 1,00 (7/7 ; IC95 0,65–1,00) | 0,44 (4/9 ; IC95 0,19–0,73) | 0,44 (4/9 ; IC95 0,19–0,73) | 1,00 (9/9 ; IC95 0,70–1,00) | 4 / 0 / 5 / 9 | 1,00 (4/4 ; IC95 0,51–1,00) | 0,61 |
| `2026-12-01-prompt-v2.json` — après (hybride+rerank@5+mmr0.7+sections×0.25) | 10 | 0,70 (7/10 ; IC95 0,40–0,89) | 0,60 (6/10 ; IC95 0,31–0,83) | 0,67 (6/9 ; IC95 0,35–0,88) | 0,67 (6/9 ; IC95 0,35–0,88) | 0,89 (8/9 ; IC95 0,56–0,98) | 6 / 1 / 3 / 8 | 0,86 (6/7 ; IC95 0,49–0,97) | 0,75 |
| `2026-12-01-prompt.json` — après (hybride+rerank@5+mmr0.7+sections×0.25) | 12 | 0,58 (7/12 ; IC95 0,32–0,81) | 0,67 (8/12 ; IC95 0,39–0,86) | 0,67 (6/9 ; IC95 0,35–0,88) | 0,67 (6/9 ; IC95 0,35–0,88) | 0,89 (8/9 ; IC95 0,56–0,98) | 6 / 1 / 3 / 8 | 0,86 (6/7 ; IC95 0,49–0,97) | 0,75 |
