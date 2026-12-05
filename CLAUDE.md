# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

SLRResearchAI automates a systematic literature review (SLR) with a chain of agents: framing (research
questions + queries) → search (OpenAlex, Crossref, Semantic Scholar) → screening → full-text documents →
verified evidence (RAG) → synthesis → quality control → report. It started as a course project (TD01–TD08);
`docs/PIPELINE.md` maps each TD to its module and explains each handoff "gap" that the pipeline fills.

Code comments, docstrings, UI text, reports and commit messages are in **French**; keep that convention.
Commits follow Conventional Commits with a scope, e.g. `feat(reporting): ajoute ...`, `perf(pipeline): ...`.

## Commands

```bash
pip install -r requirements.txt      # Windows: .venv\Scripts\python -m pip install -r requirements.txt
cp .env.example .env                 # GROQ_API_KEY, GROQ_MODEL (Groq is the only LLM provider)

pytest -q                            # full suite: recorded data, no LLM, no network
pytest tests/pipeline/test_slr_pipeline.py::test_name -q   # a single test

streamlit run app.py                 # main UI
python run_slr.py --offline          # replays data/course_artifacts/, deterministic, no LLM/network
python run_slr.py --live --topic "..." [--interactive] [--no-cache] [--no-llm-judge] ...
python run_slr.py --live --topic "..." --resume-from screening [--resume-dir runs/<run>]  # reprise (défaut : sur place)
python run_slr.py --live --topic "..." --max-llm-calls 150 [--no-feedback]   # plafond d'appels LLM ; sans rétroaction
python run_slr.py --live --topic "..." --compare-strategies   # synthèse : plans direct, CoT et ToT tous générés (+5 appels)
python run_slr.py --live --topic "..." --no-picoc   # screening LLM sans les critères PICOC (comparaison avant/après)

python scripts/run_query_planning.py --mock      # query generation only, zero LLM calls
python scripts/run_query_planning.py --live      # real Groq call(s): one in JSON mode (gpt-oss), capped by --max-calls
python scripts/calculate_metrics.py              # metrics (incl. Cohen's kappa) from a run directory
python scripts/compare_query_planning.py --live  # before/after query comparison only (up to 4 Groq calls); --replay <dir> = no call
python scripts/evaluate_rag.py --label "..."  # RAG benchmark (no LLM/network) → data/rag_benchmark/history.jsonl + docs/RAG_METRIQUES.md
python scripts/compare_picoc_screening.py --replay data/picoc_screening/20261201-pdm  # screening sans/avec PICOC, 0 appel (--live : 2×N appels Groq, ask first)
python scripts/replay_rag.py <run_dir> <out.json>  # real RAG-only replay on a live run (~1 Groq call per (RQ, paper)); ask first
python scripts/profile_rag.py <run_dir> [--cold] [--prewarm]  # RAG timing per component, LLM from disk cache only (0 Groq call)
```

`pytest.ini` sets `pythonpath = .` and `testpaths = tests`. There is no linter/formatter configured.
`--offline` and `data/course_artifacts/` exist only for tests/CI; they are not exposed in the UI.
Live runs consume the user's Groq quota: prefer `--mock`/`--saved`/
`--replay`, and ask before spending tokens.

## Architecture

### Dependency rule (enforced by convention, not tooling)

`slrresearch/` has one sub-package per stage (`protocol`, `search`, `screening`, `documents`, `rag`,
`synthesis`, `quality`, `reporting`) plus `core` (shared). **A business package never imports `pipeline/`
or another business package** — only `core`. `pipeline/` is the only place that knows all of them and
writes the handoff adapters between stages. Shared contracts that two stages need (e.g. `EvidenceItem`)
live in `core/` (`core/evidence.py` is re-exported by `synthesis/planning_models.py` so that `quality/`
does not depend on `synthesis/`). To add a stage: new sub-package, its adapters in
`pipeline/stages/<stage>.py`, a `run_<stage>` runner wired in `pipeline/slr_pipeline.py` (`STAGE_ORDER` in
`checkpoint.py`). `slr_pipeline.py` only orchestrates; it re-exports every stage name (tests and scripts import
from it, and monkeypatch names such as `build_query_plan` there).

### Pipeline and dependency injection

- `pipeline/slr_pipeline.py`: `run_slr(SLRConfig, SLRComponents)` chains `*_stage` functions, writes one JSON
  artifact per stage, the report, exports and PRISMA diagram. A stage can halt the run (`halted_at`), e.g.
  screening cases with no human arbiter stay *pending* and never enter the synthesis.
- `run_slr` loops over `STAGE_ORDER` (`pipeline/checkpoint.py`: framing → search → screening → documents →
  evidence → synthesis); each `run_<stage>(run: RunState, sc: StageContext)` fills the typed `RunState` (no more
  `ctx` dict; `build_slr_report(run, synthesis, evidence)` reads it) and returns a halt label or None.
- Resume: after framing/search/screening/documents, `save_checkpoint` writes `artifacts/checkpoint.json` (what the
  stage JSON artifacts lack + flow/log snapshot). `SLRConfig(resume_from=..., resume_dir=...)` reloads upstream
  stages instead of recomputing them (same corpus; full texts already downloaded are reused via `source_*` copies);
  `resume_problem` explains a refusal (no checkpoint, other topic/mode). The UI « Relancer » resumes the parent run
  at `screening` (new screening decisions) or `evidence` (RAG decisions only) and falls back to a full run otherwise
  (`ui_meta.json`: `resume_from`, `resume_fallback`).
- `SLRComponents` holds everything that touches the outside world (LLM, tool registry, fetcher, arbiter,
  embeddings, judges). `pipeline/slr_components.py` builds two variants:
  `build_live_components(...)` (Groq, real APIs, PDFs) and `build_offline_components(artifact_dir)`
  (deterministic `OfflineChatModel`, replayed search results). Tests rely on the offline/injected variants —
  new external dependencies should be injected through `SLRComponents`, not called directly from a stage.
- `pipeline/slr_quality.py`: adapter from synthesis to the TD08 quality supervisor; repairs are routed by
  `repair_target` (`quality→writing→quality` or `quality→rag→writing→quality`). Supervisor budgets are
  raised (`max_handoffs=11`, `budget=10`) because the defaults stop before the second Quality pass.
- Failure isolation (`core/failures.FailureLog`): each (RQ, paper) pair in `evidence_stage` and each LLM call in
  `quality_stage` (judge, relevance, `quality→rag` repair) is an isolated unit — an exception left after retries marks
  that unit (`outcome="error"` in traces, `errors` in artifacts, `evidence_errors`/`quality_errors` in `flow`) and the
  stage continues; after 3 consecutive failures the breaker opens and remaining pairs are `skipped`. Facet-provider
  failures fall back to generic facets. New LLM calls inside a stage should follow the same pattern.
- `SLRConfig.on_event(kind, **data)` is the live-progress hook used by the UI (`ui/events.py`), which
  appends to `events.jsonl` in the run directory.

### LLM layer (`core/`)

- `core/config.py` builds the Groq model; `core/llm.py` wraps it in `JsonFallbackModel`, which adds a JSON
  fallback for `with_structured_output`, retries (`core/retry.py`: exponential backoff + jitter on 429/5xx,
  honours `Retry-After`), and an optional disk cache (`core/cache.py`, `.cache/llm/`, key = model + schema +
  exact prompt; only successful responses stored). Changing a prompt therefore invalidates its cache entry.
  On Windows `os.replace` is refused while another thread reads or replaces the file: keep cache file access
  behind `DiskCache._io_lock`.
  A text response that the caller cannot parse should be evicted with `JsonFallbackModel.forget(prompt)`.
- Embeddings: live uses local dense multilingual embeddings (`core/embeddings.DenseEmbeddings`,
  paraphrase-multilingual-mpnet, from the local Hugging Face cache, never downloaded during a run; optional
  `requirements-dense.txt`) with an SQLite vector cache (`core/vector_cache.py`, `.cache/embeddings/`); without
  the model it falls back to the in-memory hashing embeddings (lexical). No vector DB on purpose (per-document
  exact search). Cross-encoder reranker `core/reranker.py`, on by default in live on the top 5 candidates only
  (`LIVE_RERANK_POOL`; `--no-rerank` disables it; ~1.25 s CPU per scored pair; skipped for a single candidate). Live chunks are 2 000 characters (`LIVE_CHUNK_SIZE`). Every evidence quote is verified verbatim against its source before acceptance
  (`grounded_extractor`), so correctness does not depend on retrieval quality.
- LLM screening runs in parallel (`screening_stage(..., max_workers=4)`); human arbitration stays sequential.
  Evidence pairs of the same RQ run in parallel too (`evidence_workers`, live 4), assembled in document order so
  ids/traces equal the sequential run; RQs stay sequential (cross-RQ duplicate rule). Dense models and the
  reranker share ONE inference lock (`core/embeddings.INFERENCE_LOCK`, all logical cores): concurrent models
  fought for the CPU. Texts missing from the vector cache are computed once per call. The documents stage
  pre-encodes each downloaded full text in the background (`prewarm_dense_cache`). Measured with
  `scripts/profile_rag.py`: evidence stage 340 s → 143 s cold, identical evidence (`docs/AMELIORATION_RAG.md`).
- Global LLM budget (`core/budget.CallBudget`, `--max-llm-calls`): shared by all `JsonFallbackModel`s, cache hits
  are free; `BudgetExceeded` is never retried and is absorbed by the failure isolation of each stage.
- Feedback to search (`pipeline/stages/feedback.py`, `feedback_rounds`, live 2, `--no-feedback`): fewer than 3
  included studies, or RQs without evidence, run the plan's not-yet-executed `broad`/`core` query (per RQ),
  screen only NEW papers, and (evidence trigger) fetch them and run the RAG for the uncovered RQs only. Each
  trigger fires at most once; rounds are listed in the report (section 2) and kept in the checkpoint.
- Synthesis works for any number of RQs (`synthesis.plan_and_execute.strategy_rq_order`, same order as TD07 for
  RQ1–RQ3). Selection keeps the FIRST strategy with the best (coverage, consistency, completeness): live stops as
  soon as a plan is optimal (`pipeline/stages/synthesis.compare_until_optimal`, CoT/ToT then never generated, same
  executed plan; `--compare-strategies` restores the full TD07 comparison, offline keeps it). The live quality judge is `slr_quality.build_claim_judge`: contested claims come back in a structured
  field and become findings; repair routing reads findings only, never the feedback text.

### RAG (`rag/`, wired in `slr_pipeline.evidence_stage`)

- Chunks are windows of whole sentences (`rag/chunking.py`, ids `…_p3_s4`) carrying a detected `section`;
  retrieval scores are weighted by section (`SECTION_WEIGHTS`, softened by `RetrievalConfig.section_strength`:
  live 0.25 — at full strength it overrode the RRF ranking).
- `RetrievalConfig` (`rag/retrieval.py`, `SLRComponents.retrieval`): hybrid BM25 + dense RRF, reranker, MMR.
  Live config in `slr_components.build_live_retrieval` (hybrid + MMR 0.7 + rerank@5, `evidence_memory=6`).
- Agent tools (`evidence_tools`): `lexical` = BM25 (`rag/retrieval.py`, FR+EN stopwords, accent folding, light
  stemming) over the RQ **plus** English queries from the query plan (`rq_retrieval_queries`) and facet hints,
  fused by RRF — RQs may be French or English; `semantic` = injected embeddings. Scores are normalised to [0, 1].
- Live: programmatic decider (`controlled_decider`), sentence extractor with `max_picks=2` (one call, list of
  proposals), cross-RQ duplicate rule (`extract_pair_evidence`), and a real `quality→rag` repair
  (`make_evidence_repairer` → `quality_stage(evidence_repairer=...)`).
- RAG behaviour is traced per (RQ, paper) in `slr_evidence.json` `traces` and summarised by `rag/diagnostics.py`
  (selection / proposal-rejection rates, causes): shown in the report (section 4, « Comportement du RAG »), the UI
  evidence tab (`rag_behaviour_view`) and `calculate_metrics.py`.
- Human in the loop for the RAG (`pipeline/human_feedback.py`, contract `core/feedback.py`): only conflicting cases
  (near-exact quotes, evidence contested by quality) are queued (`evidence_review_queue.json`, max 10); decisions
  are remembered in `runs/rag_feedback.jsonl` (`SLR_FEEDBACK_PATH`) and never asked twice; the RAG decides alone
  on a case type once its measured agreement with the human is ≥ 90 % over ≥ 8 decisions (self-evaluation).
- **Measure every RAG change**: `python scripts/evaluate_rag.py --label "..."` (oracle replaces the LLM; benchmark
  in `data/rag_benchmark/benchmark.json`, FR and EN questions plus 10 probe questions without plan terms; flags
  `--embeddings dense --hybrid --rerank [--rerank-pool N --rerank-cold] --mmr --section-strength --memory --chunk-size` pick the config, recorded with each
  entry); keep the history. Details: `docs/AMELIORATION_RAG.md`.
- Precision/recall of the evidence actually kept by the LLM cannot come from the oracle benchmark: they are
  computed per (RQ, paper) pair (`rag/evidence_metrics.pair_confusion`, Wilson CIs in `core/stats.py`) from the
  recorded Groq replays in `data/rag_benchmark/live_checks/` and rendered at the end of `docs/RAG_METRIQUES.md`.
  Always report k/n next to a rate (9 annotated pairs: one pair weighs 0.11).

### Query planning (`protocol/query_planning/`)

RQ-driven query generation: decomposition into concepts/facets → boolean query building → validation →
`legacy.to_legacy_queries` converts the plan into the engine-keyed queries the search stage expects
(`openalex/crossref/semantic_scholar`; the TD02 keys `scholar/ieee/acm` are mapped via `ENGINE_MAP`).
- Live runs use the plan by default; `derive_concepts` (historical two-list method) is only the fallback when
  planning raises. Offline runs never build a plan. `plan_screening_terms` feeds the rule screening with
  topic-query terms of 4+ characters (the filter matches substrings).
- `build_topic_query` adds a domain anchor when the RQs share fewer than two essential concepts: the phrase
  found in a majority of RQs, otherwise a single task concept. Never OR-merge several concepts there (sector
  lists made the topic query far too broad).
- `planned_searches` (`slr_pipeline.py`) runs the topic query on every engine plus one query per RQ on
  OpenAlex (`focused` = topic query AND an OR group of RQ-specific terms), targeting ~30 raw results to limit
  LLM screening cost. The other query types are recorded in the plan but not executed. The `focused` type is
  deliberately exempt from the essential-concept and redundancy checks in `validator.py`.
- The planner uses `SLRComponents.query_model` (`tune_for_planning`: for gpt-oss models, JSON mode, larger
  output budget, low reasoning). In JSON mode the tool-call structured output is skipped (one LLM call).
- PICOC (`query_planning/picoc.py`, contract `core/picoc.py`): derived from the concept facets with zero extra LLM
  call (task/data → Population, technology/method → Intervention, baseline → Comparison, outcome → Outcome,
  context → Context). Stored in `SearchPlanArtifact.picoc` (`search_plan.json`), shown in the report (section 1,
  « Périmètre PICOC », with per-RQ coverage and a warning when an RQ lacks population or intervention) and the UI
  Sources tab, and passed to the LLM screening as eligibility criteria (`SLRConfig.picoc_screening`, `--no-picoc`
  to compare). Without a PICOC the screening prompt is byte-identical to the TD05 one (cache entries kept).
  With a PICOC the rule filter A includes only when a population AND an intervention term appear (whole words,
  accent-folded; `picoc_rule_decisions`); explicit user include terms still suffice alone. When A abstains
  (no signal, abstract present) a confident LLM decision (≥ `SLRConfig.llm_alone_threshold` 0.80, verified
  quote, no human request) is applied alone (`auto_rule="llm_alone"`, `stats.llm_alone`; `--no-llm-alone` =
  TD05 rule). `ScreeningRecord.decided_by` stays `automatic`/`human` (fixed contract).
  Measured effect and limits: `docs/AMELIORATION_PICOC.md`.
- `runner.py` + `scripts/run_query_planning.py` run planning in isolation. Regression tests replay a real Groq
  response (`tests/protocol/fixtures/pdm_live_gpt_oss_20b.json`). Measurements and limits:
  `docs/AMELIORATION_REQUETES.md`.

### UI and outputs

`app.py` (Streamlit) uses `ui/run_service.py` (`RunData`, `load_run`, `list_runs`) and `ui/views.py`.
Each UI run writes to `runs/<timestamp>-live/` (never overwritten; `SLR_RUNS_DIR` overrides the root);
the CLI writes to `runs/latest/` (wiped each run). Contents: `slr_report.md`, `artifacts/*.json`,
`exports/` (BibTeX/RIS/CSV), `prisma_flow.svg`. `runs/` and `.cache/` are git-ignored.

### Security (`docs/SECURITE.md`)

- UI auth (`ui/auth.py`): no default password; `SLR_UI_PASSWORD_HASH` (PBKDF2, `scripts/hash_password.py`) or a
  strong `SLR_UI_PASSWORD`; 5 failures lock the user 5 min. Never commit `.env` (`tests/test_no_secrets.py` fails
  on any tracked key).
- Any download of a URL coming from metadata or HTML goes through `documents/safe_download.py`
  (`safe_client` + `bounded_get`: public addresses only, redirects re-checked, size cap).
- Paper text is untrusted: new prompts that embed titles/abstracts/chunks use `core/untrusted.sanitize_untrusted`
  and treat `injection_signals` as "route to human / not evidence", never as instructions.
- Dependencies: `python scripts/audit_dependencies.py` (pip-audit on `requirements-lock.txt`; `--lock` regenerates it).

### Tests

`tests/` mirrors `slrresearch/`. Tests must not hit the network or an LLM: use the offline components,
fixtures (`tests/*/fixtures/`), or saved responses.
