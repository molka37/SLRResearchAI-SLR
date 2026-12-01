# Sécurité

Cinq chantiers, chacun vérifié par des tests (`pytest -q`, aucun réseau ni LLM).

| # | Risque | Mesure | Code | Tests |
|---|--------|--------|------|-------|
| 1 | Clé API exposée | Clé retirée du code (commit `8dbd55a`) ; `.env` et `.env.*` ignorés ; un test échoue si une clé (Groq, OpenAI, Anthropic, AWS, clé privée) ou une valeur `GROQ_API_KEY=` / `SLR_UI_PASSWORD=` entre dans un fichier suivi. La clé saisie dans l'interface reste en mémoire de session, jamais écrite sur disque. | `.gitignore`, `.env.example` | `tests/test_no_secrets.py` |
| 2 | Compte `admin` / `admin` | Plus de mot de passe par défaut. Empreinte PBKDF2-SHA256 (600 000 itérations, sel aléatoire) via `scripts/hash_password.py`, ou mot de passe en clair ≥ 10 caractères, ni courant ni égal à l'identifiant. Comparaison en temps constant ; 5 échecs → identifiant bloqué 5 min (compteur partagé par les sessions). | `slrresearch/ui/auth.py` | `tests/ui/test_auth.py` |
| 3 | Téléchargement PDF | Les URL viennent de métadonnées publiques : schéma http(s) seul, pas d'identifiants dans l'URL, hôte résolu vers des adresses **publiques** uniquement (pas de 127.0.0.1, 10.x, 192.168.x, 169.254.169.254…), contrôlé avant chaque requête **redirections comprises** ; 5 redirections max ; corps lu en flux et plafonné à 40 Mo ; PDF de plus de 300 pages refusé. | `slrresearch/documents/safe_download.py`, `pdf_loader.py`, `pipeline/stages/documents.py` | `tests/documents/test_safe_download.py` |
| 4 | Injection de consigne (prompt injection) | Titres, résumés et textes intégraux sont des données non fiables. Caractères invisibles (largeur nulle, bidi, contrôle) retirés des prompts de screening ; formulations du type « ignore les instructions précédentes » (FR/EN, lettres pleine chasse comprises) : au screening le LLM n'est **pas appelé** et l'article va à l'humain ; au RAG la phrase n'est jamais proposée comme preuve. S'ajoutent les défenses structurelles existantes : sortie Pydantic, identifiants imposés par le code, citations vérifiées mot pour mot, interface qui échappe le HTML. | `slrresearch/core/untrusted.py`, `screening/llm_screening_agent.py`, `rag/sentence_extractor.py` | `tests/core/test_untrusted.py`, `tests/screening/test_llm_screening.py`, `tests/rag/test_sentence_extractor.py` |
| 5 | Dépendances | Bornes de version sur chaque paquet (`httpx` compris) ; versions exactes de l'environnement testé dans `requirements-lock.txt` ; audit des vulnérabilités connues avec `python scripts/audit_dependencies.py` (pip-audit, base PyPA/OSV). | `requirements*.txt`, `scripts/audit_dependencies.py` | — |

## Mesures

- Faux positifs du détecteur d'injection : 0 sur 446 textes enregistrés (résumés, pages, preuves des
  `data/`, `runs/` et fixtures) ; aucun de ces textes n'est modifié par le nettoyage, donc les prompts et les
  entrées du cache LLM restent identiques octet pour octet.
- Banc RAG (`scripts/evaluate_rag.py`, configuration live, entrée 18) : 74 métriques identiques à l'entrée 17,
  seules les durées varient.
- Audit des dépendances (pip-audit 2.10.1, 01/12/2026) : aucune vulnérabilité connue dans les 93 paquets de
  `requirements-lock.txt`. Seul `pip` 24.3.1 du `.venv` en avait (12 avis PYSEC-2026) : mis à jour en 26.3.
- Motifs volontairement étroits : « system prompt » ou « act as a reviewer » figurent dans de vrais articles
  sur les LLM pour les revues systématiques et ne sont pas signalés.

## Limites connues

- La détection d'injection repose sur des motifs : une consigne reformulée peut passer. Elle reste alors
  contenue par les défenses structurelles (le LLM ne choisit qu'une décision bornée ou un numéro de phrase,
  dont le texte est recopié par le code et vérifié dans la source).
- Garde SSRF : la résolution DNS précède la connexion ; un DNS hostile pourrait répondre différemment entre
  les deux (DNS rebinding). Risque faible pour un outil local qui ne renvoie jamais la réponse brute.
- Authentification : un seul compte, verrou pour une interface locale ; pas de HTTPS intégré. Pour une
  exposition sur un réseau, placer Streamlit derrière un proxy HTTPS.
- La clé Groq qui figurait dans le code reste lisible dans l'historique git du dépôt public : elle doit être
  **révoquée** sur la console Groq (réécrire l'historique ne suffit pas, il a pu être copié).
