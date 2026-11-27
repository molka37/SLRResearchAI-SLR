# Amélioration de la génération des requêtes de recherche

Note pour la présentation. Essai réel du 27/11/2026 : Groq (`openai/gpt-oss-20b`) et OpenAlex.
Seule la génération de requêtes a été exécutée (aucun screening, RAG ni synthèse).

## Sujet et questions de recherche (identiques avant et après)

**Sujet :** Impact of Generative AI on Industrial Predictive Maintenance

- **RQ1** : l'IA générative améliore-t-elle la précision de la prédiction des pannes ?
- **RQ2** : quels impacts économiques et opérationnels face à la maintenance prédictive traditionnelle ?
- **RQ3** : comment générer des données de panne synthétiques pour rendre les modèles plus robustes ?

(Les RQ ont été données en anglais au test ; elles sont traduites ici.)

---

## Diapo 1 — Le problème (avant)

- Le LLM donnait seulement **deux listes de mots** : « tâche » et « technologie ».
- **Une seule requête** pour tout le sujet : les RQ n'avaient pas de requête propre.
- Crossref et Semantic Scholar recevaient **le titre du sujet tel quel**.
- Dans cet essai, la liste « tâche » contenait *synthetic data generation* reliée par **OR** :
  un article sur les données synthétiques en santé suffisait.

## Diapo 2 — La solution (après)

1. **Décomposition de chaque RQ** en concepts (LLM) : synonymes, acronymes, rôle
   *essentiel / complémentaire / contextuel*.
2. **Construction des requêtes par du code Python**, sans LLM : `core`, `broad`, `technical`,
   `methodological`, `application`, `focused`, français (un type sans matière distincte est omis).
3. **Validation automatique** : syntaxe booléenne, concepts essentiels présents, termes trop
   génériques, requêtes redondantes.
4. **Requête principale** avec technologie ET domaine, plus des requêtes dédiées aux RQ sur OpenAlex.
5. **Repli** vers l'ancienne méthode si le plan échoue.

**Outils :** Groq + LangChain (`ChatGroq`, mode JSON), Pydantic, analyseur booléen et validateur
écrits en Python, API OpenAlex / Crossref / Semantic Scholar, pytest.

## Diapo 3 — Avant / après : les requêtes

**Avant — OpenAlex**

```
("failure prediction" OR "maintenance forecasting" OR "synthetic data generation")
AND ("generative AI" OR "large language model" OR "GPT")
```

**Avant — Crossref et Semantic Scholar** : `Impact of Generative AI on Industrial Predictive Maintenance`

**Après — OpenAlex (requête principale)**

```
("generative AI" OR "generative artificial intelligence" OR GAN OR "generative adversarial network"
 OR VAE OR "variational autoencoder")
AND ("predictive maintenance" OR "predictive failure prediction" OR "failure prediction"
 OR "maintenance prediction")
```

**Après — Crossref et Semantic Scholar** : `generative AI predictive maintenance`

## Diapo 4 — Avant / après : les résultats sur OpenAlex

| Requête principale | Avant | Après |
|---|---:|---:|
| Articles correspondants (titre + résumé) | 1182 | 789 |
| Parmi les 10 premiers titres : évoquent la maintenance ou la prédiction de pannes | **0 / 10** | **10 / 10** |

Exemples **avant** (hors sujet) :
- *Synthetic data generation in digital health: a survey of generative AI and large language models*
- *Socially Aware Synthetic Data Generation for Suicidal Ideation Detection Using Large Language Models*

Exemples **après** :
- *Generative AI for Predictive Maintenance for Manufacturing: A Survey*
- *A Maintenance-prediction Method for Aircraft Engines using Generative Adversarial Networks*

> Méthode : lecture manuelle des seuls titres, sur un sujet et un essai. Ce n'est pas une mesure
> de précision scientifique, et le rappel n'est pas mesuré.

## Diapo 5 — Autres améliorations

| Point | Pendant la mise au point | Maintenant |
|---|---|---|
| Domaine perdu dans la requête principale | un essai ne gardait que l'IA générative | domaine ajouté s'il manque |
| RQ2 trop stricte | 0 article avec la requête stricte | requête élargie : IA générative ET maintenance prédictive |
| Requêtes par RQ | générées mais jamais exécutées | une requête `focused` par RQ sur OpenAlex (30 résultats au plus au total) |
| Erreur d'API (quota, réseau) | non rattrapée par le planificateur | repli vers les anciennes requêtes |
| Réponse du LLM | échecs : sans JSON ou JSON mal formé | mode JSON + budget de sortie élargi |

Cette colonne « pendant la mise au point » compare avec la **première version** de l'amélioration,
pas avec le système d'origine.

## Diapo 6 — Une requête ciblée par RQ

**Principe :** le sujet commun **ET au moins un** des termes propres à la RQ (groupe `OR`).

```
(IA générative) AND (maintenance prédictive) AND (termes propres à la RQ)
```

| RQ | Termes ajoutés (résumé) |
|---|---|
| RQ1 | précision de prédiction |
| RQ2 | impact économique **ou** opérationnel (coûts, ROI, temps d'arrêt…) |
| RQ3 | données de panne synthétiques **ou** robustesse du modèle |

**Mesure sur OpenAlex**, avec la même réponse du LLM avant et après cette correction :

| | Avant correction | Après correction |
|---|---|---|
| RQ1 | mêmes 4 premiers titres que la requête principale | 4 renvoyés, **3 nouveaux** (267 correspondances) |
| RQ2 | requête identique à la principale | 4 renvoyés, **4 nouveaux** (152 correspondances) |
| RQ3 | **0 article** | 4 renvoyés, **4 nouveaux** (13 correspondances) |
| Titres différents obtenus d'OpenAlex | 10 | **17** |

« Nouveau » = titre absent des résultats OpenAlex précédents dans la même recherche. La requête
principale renvoie désormais 6 résultats au lieu de 10, car RQ2 a sa propre requête.

> Nouveau ne veut pas dire pertinent. D'après les titres, certains sont périphériques (par exemple la
> corrosion dans les réseaux d'égouts pour RQ1) et d'autres n'évoquent pas l'IA générative
> (*Predictive maintenance for aircraft cost reduction using machine learning*). Le tri reste nécessaire.

## Diapo 7 — Limites et suite

- La pertinence des articles apportés par les requêtes par RQ n'a pas été évaluée sur les résumés.
- RQ3 reste étroite : 13 correspondances.
- Certaines expressions générées sont peu naturelles (*predictive failure prediction*).
- Les requêtes en français sont générées mais pas exécutées.
- Crossref et Semantic Scholar n'ont pas été comparés sur leurs résultats.
- **Fiabilité à confirmer :** sans le mode JSON, avec le même budget élargi et le même raisonnement
  court, 1 lancement a réussi et 3 ont échoué (JSON invalide). Avec le mode JSON, les 2 lancements
  effectués ont réussi : c'est encore peu.

## Diapo 8 — Coût et robustesse (dernière amélioration)

| | Avant cette amélioration | Maintenant |
|---|---|---|
| Ancienne extraction de concepts | lancée **en plus** du nouveau plan | seulement si le plan échoue |
| Format de réponse | un premier appel toujours refusé par Groq (gpt-oss), puis un second | **un seul appel** en mode JSON |
| Réponse invalide | gardée en cache, relue à la relance | retirée du cache |

**Appel réel mesuré** (mêmes objets que le pipeline, planificateur seul) : **1 appel, 1519 jetons**
(702 en entrée, 817 en sortie), 15 requêtes valides, requête principale
`generative AI predictive maintenance`.

À titre de repère, l'ancienne extraction seule avait rapporté 567 jetons : le nouveau plan reste
**plus coûteux** que l'ancienne méthode, en échange de requêtes par question de recherche.

## Reproduire le test (cette partie seulement)

```powershell
.venv\Scripts\python scripts\compare_query_planning.py --live
```

Rejouer un essai sans consommer de jetons (dossier local, ignoré par git) :

```powershell
.venv\Scripts\python scripts\compare_query_planning.py --replay runs\query_planning\20261127-133421-compare
```

Les diapos 3, 4 et 6 viennent de l'essai enregistré dans ce dossier. Chaque nouvel appel au LLM peut
produire des termes, et donc des chiffres, différents.

Le rapport détaillé est `comparison.md` dans ce dossier. Les volumes OpenAlex peuvent changer
avec le temps.
