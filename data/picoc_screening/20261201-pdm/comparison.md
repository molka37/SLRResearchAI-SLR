# Screening LLM sans / avec PICOC — 2026-12-01 17:43

Corpus : `20261125-134636-live` (20 articles), filtre A identique (inclusion : generative ai, gpt, large language model, maintenance planning).

Critères PICOC transmis :

- Population (P) : Predictive Failure Prediction (Predictive Failure Prediction, Failure Prediction, Predictive Maintenance) ; Synthetic Failure Data Generation (Synthetic Failure Data Generation, Synthetic Failure Data, Synthetic Fault Data)
- Intervention (I) : Generative AI (Generative AI, Generative Artificial Intelligence, GAN)
- Comparaison (C) : Traditional Predictive Maintenance (Traditional Predictive Maintenance, Conventional Predictive Maintenance, Predictive Maintenance without AI)
- Résultat (O) : Prediction Accuracy (Prediction Accuracy, Accuracy, Prediction Performance) ; Economic Impact (Economic Impact, Cost Savings, Return on Investment) ; Operational Impact (Operational Impact, Operational Efficiency, Downtime Reduction) ; Robustness of Predictive Maintenance Models (Model Robustness, Predictive Maintenance Model Robustness, Model Resilience)
- Contexte (C) : Industrial Predictive Maintenance (Industrial Predictive Maintenance, Manufacturing Predictive Maintenance, Industrial Equipment Maintenance)

| Variante | B include | B exclude | B uncertain | Accord A/B | κ A/B | Auto | Humain | Erreurs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| run source (sans PICOC, 1er tirage) | 7 | 10 | 3 | 9/20 | 0.267 | 6/20 | 14/20 | 0 |
| sans PICOC (2e tirage) | 7 | 11 | 2 | 9/20 | 0.29 | 6/20 | 14/20 | 0 |
| avec PICOC | 3 | 15 | 2 | 5/20 | 0.143 | 2/20 | 18/20 | 0 |

Décisions B qui changent entre deux tirages SANS PICOC (bruit du LLM) : 1/20.
Décisions B qui changent SANS → AVEC PICOC : 4/20.

| Article | Titre | Sans PICOC | Avec PICOC | Raison avec PICOC |
|---|---|---|---|---|
| `W4400101673` | Large Language Model-based Chatbot for Improving Human-Centricity in Maintenance Planning  | include | exclude | Intervention present: Generative AI (Large Language Model-based Chatbot) ; Population absent: no mention of Predictive Failure Prediction or Synthetic Failure Data Generation |
| `W7203924579` | Generative AI for enhanced management of bridge historical records | include | exclude | Intervention (Generative AI) present ; Population (Predictive Failure Prediction / Synthetic Failure Data Generation) absent |
| `W7214516386` | Agentic generative AI for aviation MRO scheduling : A capability-gated autonomy framework | include | exclude | Population criterion (Predictive Failure Prediction / Synthetic Failure Data Generation) not addressed; article focuses on scheduling, not predictive maintenance. |
| `W4417455619` | Wind farm maintenance planning: an intelligent solution based on LLM optimization | include | exclude | Population (Predictive Failure Prediction) not addressed; article focuses on maintenance planning rather than predictive failure prediction. |

Changements entre les deux tirages sans PICOC : `W4396648486` uncertain→exclude.

## Règles de décision rejouées (réponses LLM enregistrées, 0 appel)

| Configuration | Auto | dont LLM seul | Humain | Inclus auto | Exclus auto |
|---|---:|---:|---:|---:|---:|
| TD05 (avant PICOC) | 6/20 | 0 | 14/20 | 6 | 0 |
| PICOC dans le prompt seulement | 2/20 | 0 | 18/20 | 2 | 0 |
| PICOC prompt + LLM seul si A s'abstient | 9/20 | 7 | 11/20 | 2 | 7 |
| PICOC complet : prompt + A « P ET I » + LLM seul (défaut) | 15/20 | 14 | 5/20 | 2 | 13 |
| `--no-picoc` : TD05 + LLM seul | 13/20 | 7 | 7/20 | 6 | 7 |

Configuration par défaut, article par article :

| Article | Titre | A | LLM | Décision | Par |
|---|---|---|---|---|---|
| `10.70675/30cbce0dz2902z469fz9ec1zc32b164b58dd` | Méthode prédictive d'évaluation de la gêne olfactive sur un territoire | uncertain | exclude | exclude | LLM seul |
| `10.70675/120630bdz1239z4597z8fa5ze46e6813a0c6` | Modélisation et apprentissage automatique pour la maintenance prédicti | uncertain | exclude | exclude | LLM seul |
| `10.70675/a0c4aeedz795fz4836zb17az4359047dfc42` | Stratégie d'implémentation de la maintenance prédictive dans un contex | uncertain | exclude | exclude | LLM seul |
| `10.70675/d382b1fdz0c51z4717z8184zd030e66c6150` | Extraction et formalisation de la connaissance sur la maintenance indu | uncertain | exclude | exclude | LLM seul |
| `10.70675/610b98c6zfb3dz461dz9167za21cd3ab4c43` | Industrie du futur : Caractérisation de la maintenance prédictive | uncertain | exclude | exclude | LLM seul |
| `10.51257/a-v1-mt9572` | La maintenance prédictive intelligente pour l'industrie 4.0 | uncertain | uncertain | — | humain (en attente) |
| `10.51257/a-v1-ia1040` | Déployer une IA de confiance en maintenance industrielle | uncertain | uncertain | — | humain (en attente) |
| `10.63917/mem.2005.729` | IMPACT D’UNE ZONE INDUSTRIELLE DE LA COMMUNE DE TANJOMBATO SUR LA QUAL | uncertain | exclude | — | humain (en attente) |
| `10.70675/dee5a34cz0207z482dza512zd2f731b27380` | Attractivité des visages chez les mandrills et les humains : apport de | uncertain | exclude | exclude | LLM seul |
| `10.70675/168a4166zcf0cz4018z9660zd06aaf33b41d` | Synthèse d'observateurs et développement de capteurs intelligents pour | uncertain | exclude | exclude | LLM seul |
| `W4416595560` | Generative large language models for predictive maintenance planning | uncertain | include | — | humain (en attente) |
| `W4400101673` | Large Language Model-based Chatbot for Improving Human-Centricity in M | uncertain | exclude | exclude | LLM seul |
| `W7203924579` | Generative AI for enhanced management of bridge historical records | uncertain | exclude | exclude | LLM seul |
| `W4414054255` | Generative AI-Assisted Digital Twin for Power Asset Management | include | include | include | accord A/LLM |
| `W7133559348` | Customising Electricity Contracts at Scale With Large Language Models | uncertain | exclude | exclude | LLM seul |
| `W4404030263` | Generative AI-based Health Monitoring and Prediction of Electrical Sub | uncertain | include | include | LLM seul |
| `W4391971842` | Sustainability Bias in Utility and Infrastructure Related Large Langua | uncertain | exclude | exclude | LLM seul |
| `W7214516386` | Agentic generative AI for aviation MRO scheduling : A capability-gated | include | exclude | — | humain (en attente) |
| `W4396648486` | A Pre-training Method Inspired by Large Language Model for Power Named | uncertain | exclude | exclude | LLM seul |
| `W4417455619` | Wind farm maintenance planning: an intelligent solution based on LLM o | uncertain | exclude | exclude | LLM seul |

Aucune décision humaine sur ce corpus : ces chiffres décrivent le comportement du screening, pas sa justesse. Les articles qui changent sont à relire pour trancher.
