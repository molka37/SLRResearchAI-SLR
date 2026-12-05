"""SLRResearchAI : revue de littérature automatisée, suivie agent par agent.

    streamlit run app.py

Saisissez un sujet, regardez les agents travailler en direct, puis consultez la synthèse, ses sources
et la fiabilité de chaque affirmation.
"""

from __future__ import annotations

import base64
import html
import time
import traceback
from dataclasses import replace
from pathlib import Path

import streamlit as st

from slrresearch.core.config import Settings
from slrresearch.ui import auth
from slrresearch.ui import run_service as rs
from slrresearch.ui import views as vw

st.set_page_config(page_title="SLRResearchAI", page_icon="🔬", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
.hero{background:linear-gradient(135deg,#0f172a 0%,#1e3a5f 100%);color:#fff;border-radius:14px;padding:1.4rem 1.7rem;margin-bottom:1.1rem}
.hero .kicker{font-size:.74rem;letter-spacing:.12em;text-transform:uppercase;opacity:.7}
.hero .title{font-size:1.55rem;font-weight:700;line-height:1.3;margin:.2rem 0 .5rem}
.hero .sub{opacity:.85;font-size:.95rem}
.chip{display:inline-block;padding:.12rem .65rem;margin:.35rem .35rem 0 0;border-radius:999px;background:rgba(255,255,255,.14);
      font-size:.78rem;border:1px solid rgba(255,255,255,.22)}
.chip.ok{background:rgba(34,197,94,.30)} .chip.warn{background:rgba(245,158,11,.38)}
.agent{display:flex;gap:.85rem;align-items:flex-start;padding:.75rem 1rem;margin:.4rem 0;border-radius:12px;
       border:1px solid rgba(128,128,128,.28);background:rgba(128,128,128,.05)}
.agent .num{flex:0 0 2rem;height:2rem;border-radius:50%;display:flex;align-items:center;justify-content:center;
            font-weight:700;background:rgba(128,128,128,.22)}
.agent .body{flex:1;min-width:0}
.agent .head{display:flex;justify-content:space-between;gap:.6rem;font-weight:600}
.agent .state{font-size:.74rem;font-weight:600;opacity:.75;white-space:nowrap}
.agent .role{font-size:.84rem;opacity:.72}
.agent .live{font-size:.9rem;margin-top:.3rem}
.agent .meta{font-size:.78rem;opacity:.7;margin-top:.2rem}
.agent.running{border-color:#2563eb;background:rgba(37,99,235,.09);animation:pulse 1.6s ease-in-out infinite}
.agent.running .num{background:#2563eb;color:#fff}
.agent.done .num{background:#16a34a;color:#fff}
.agent.halted{border-color:#d97706} .agent.halted .num{background:#d97706;color:#fff}
.agent.error{border-color:#dc2626;background:rgba(220,38,38,.07)} .agent.error .num{background:#dc2626;color:#fff}
.agent.waiting{opacity:.72}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(37,99,235,.32)}50%{box-shadow:0 0 0 6px rgba(37,99,235,0)}}
.now{border-left:4px solid #2563eb;padding:.5rem .9rem;margin:.2rem 0 .8rem;border-radius:0 8px 8px 0;background:rgba(37,99,235,.08)}
.feed{font-size:.86rem;border-left:2px solid rgba(128,128,128,.3);padding-left:.8rem}
.feed div{margin:.28rem 0}
.feed .t{opacity:.55;font-variant-numeric:tabular-nums;margin-right:.45rem}
.quote{border-left:4px solid #2563eb;padding:.45rem .9rem;margin:.3rem 0 .6rem;background:rgba(37,99,235,.07);
       border-radius:0 8px 8px 0;font-style:italic}
.pill{display:inline-block;padding:0 .5rem;border-radius:6px;font-size:.75rem;background:rgba(37,99,235,.15);margin-right:.3rem}
.pill.abs{background:rgba(245,158,11,.25)}
div[data-testid="stMetric"]{border-radius:12px}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

EXAMPLE_TOPIC = "Impact de l'IA générative sur la maintenance prédictive industrielle"
MIN_TOPIC_CHARS = 8


# ---------------------------------------------------------------------------
# Utilitaires d'affichage (compatibles avec les versions récentes de Streamlit)
# ---------------------------------------------------------------------------


def graph(dot: str) -> None:
    try:
        st.graphviz_chart(dot, width="stretch")
    except TypeError:  # Streamlit plus ancien
        st.graphviz_chart(dot, use_container_width=True)


def metric(col, label: str, value, help: str | None = None) -> None:
    with col:
        try:
            st.metric(label, value, help=help, border=True)
        except TypeError:
            st.metric(label, value, help=help)


def show_svg(svg: str) -> None:
    """Affiche le diagramme de flux PRISMA 2020 (SVG), fond propre quel que soit le thème."""
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    st.markdown(f'<img alt="Diagramme de flux PRISMA 2020" src="data:image/svg+xml;base64,{encoded}" style="max-width:100%;border-radius:10px;border:1px solid rgba(128,128,128,.25)">', unsafe_allow_html=True)


@st.cache_data(ttl=20, show_spinner=False)
def cached_readiness(api_key: str):
    settings = replace(Settings(), groq_api_key=api_key) if api_key else Settings()
    return rs.live_readiness(settings)


def effective_key() -> str:
    # La clé saisie après un quota épuisé prime : les relances suivantes de la session l'utilisent aussi.
    return (st.session_state.get("quota_key") or st.session_state.get("api_key") or Settings().groq_api_key or "").strip()


@st.dialog("Fiche de l'article", width="large")
def paper_dialog(paper: dict) -> None:
    st.subheader(paper.get("title", ""))
    st.caption(f"ID {paper.get('id')} · {paper.get('source')} · DOI : {paper.get('doi') or 'non disponible'}")
    if (paper.get("abstract") or "").strip():
        with st.container(height=320, border=True):
            st.write(paper["abstract"])
    else:
        st.warning("Aucun résumé transmis par la base : la sélection a travaillé sur le titre seul.")
    if paper.get("url", "").startswith("http"):
        st.link_button("Ouvrir la notice", paper["url"])


def hero(kicker: str, title: str, sub: str = "", chips: list[tuple[str, str]] | None = None) -> None:
    chip_html = "".join(f'<span class="chip {c}">{html.escape(t)}</span>' for t, c in (chips or []))
    sub_html = f'<div class="sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(f'<div class="hero"><div class="kicker">{html.escape(kicker)}</div><div class="title">{html.escape(title)}</div>{sub_html}{chip_html}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cartes d'agents (aperçu, direct et bilan)
# ---------------------------------------------------------------------------

STATE_LABEL = {"waiting": "En attente", "running": "En cours", "done": "Terminé", "halted": "Arrêté", "error": "Échec"}
STATE_MARK = {"done": "✓", "halted": "!", "error": "✕"}


def agent_card(a: dict, *, live: bool = False, final: bool = False, preview: bool = False) -> str:
    status = a.get("status", "waiting")
    lines = ""
    if status == "running":
        lines += f'<div class="live">{html.escape(a.get("detail") or "Travail en cours…")}</div>'
    elif status in ("done", "halted") and a.get("summary"):
        lines += f'<div class="live">{html.escape(a["summary"])}</div>'
    meta = []
    if a.get("duration") is not None and not preview:
        meta.append(vw.format_duration(a["duration"]))
    if a.get("llm_calls"):
        meta.append(f"{a['llm_calls']} appel(s) LLM")
    if a.get("sources") and (live or final):
        meta.append(" · ".join(a["sources"]))
    if status == "waiting" and final:
        meta.append("Non exécuté")
    if meta:
        lines += f'<div class="meta">{html.escape(" · ".join(meta))}</div>'
    label = "" if preview else STATE_LABEL[status]
    mark = STATE_MARK.get(status, str(a["index"]))
    return (
        f'<div class="agent {"waiting" if preview else status}"><div class="num">{mark}</div><div class="body">'
        f'<div class="head"><span>{html.escape(a["name"])}</span><span class="state">{label}</span></div>'
        f'<div class="role">{html.escape(a["role"])}</div>{lines}</div></div>'
    )


def pipeline_html(state: dict, **kwargs) -> str:
    return "".join(agent_card(a, **kwargs) for a in state["agents"])


def feed_html(state: dict, limit: int = 10) -> str:
    start = state.get("started") or 0.0
    rows = [
        f'<div><span class="t">+{int(max(0, e["t"] - start))} s</span>{html.escape(e["text"])}</div>'
        for e in reversed(state["activity"][-limit:])
    ]
    return f'<div class="feed">{"".join(rows) or "<div>En attente du premier agent…</div>"}</div>'


# ---------------------------------------------------------------------------
# Lancement et suivi en direct
# ---------------------------------------------------------------------------


def start(request: dict) -> None:
    workdir = rs.new_run_dir(request.get("mode", "live"))
    bg = rs.BackgroundRun(rs.execute_run, workdir=workdir, **request)
    st.session_state["_job"] = {"bg": bg, "workdir": workdir, "topic": request["topic"]}
    st.session_state.pop("_new", None)
    st.rerun()


def live_view(job: dict) -> None:
    bg, workdir = job["bg"], job["workdir"]
    hero("Analyse en cours", job["topic"], "Chaque agent travaille à son tour ; ce que vous voyez ici est l'état réel du pipeline.")
    bar = st.progress(0.0)
    left, right = st.columns([3, 2])
    now_box, pipeline_box = left.empty(), left.empty()
    right.markdown("##### Activité en direct")
    stats_box, feed_box = right.empty(), right.empty()
    while True:
        finished = bg.done
        state = vw.pipeline_state(rs.load_events(workdir), now=time.time())
        done = sum(a["status"] in ("done", "halted") for a in state["agents"])
        bar.progress(min(1.0, (done + (0.5 if state["current"] else 0)) / len(state["agents"])))
        current = state["current"]
        now_box.markdown(
            f'<div class="now"><b>{html.escape(current["name"])}</b> travaille maintenant<br>{html.escape(current["detail"])}</div>'
            if current else '<div class="now">Préparation de l\'analyse…</div>', unsafe_allow_html=True,
        )
        pipeline_box.markdown(pipeline_html(state, live=True), unsafe_allow_html=True)
        stats_box.caption(f"⏱ {vw.format_duration(state['elapsed'])} · {state['llm_calls']} appel(s) au modèle")
        feed_box.markdown(feed_html(state), unsafe_allow_html=True)
        if finished:
            break
        time.sleep(0.5)
    st.session_state.pop("_job", None)
    if bg.error is not None:
        st.session_state["_failed"] = {"topic": job["topic"], "message": vw.friendly_error(bg.error),
                                       "trace": "".join(traceback.format_exception(bg.error)), "state": state}
        st.rerun()
    st.session_state["_pending_run"] = str(workdir)
    st.session_state["_flash"] = f"Analyse terminée en {vw.format_duration(bg.elapsed)}."
    st.rerun()


def failure_view(failed: dict) -> None:
    hero("Analyse interrompue", failed["topic"])
    st.error(failed["message"], icon="⛔")
    st.markdown(pipeline_html(failed["state"], final=True), unsafe_allow_html=True)
    with st.expander("Détail technique"):
        st.code(failed["trace"], language="text")
    if st.button("Revenir à l'accueil", type="primary", key="failed_back"):
        st.session_state.pop("_failed", None)
        st.session_state["_new"] = True
        st.rerun()


# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------


def open_history() -> None:
    """Ouvre l'analyse choisie, puis remet le sélecteur à vide pour pouvoir rouvrir la même."""
    path = st.session_state.get("_history_map", {}).get(st.session_state.get("history_pick"))
    if path:
        st.session_state["current_run"] = path
        st.session_state.pop("_new", None)
        st.session_state.pop("_failed", None)
        st.session_state["history_pick"] = None


def sidebar(busy: bool) -> None:
    with st.sidebar:
        st.markdown("## 🔬 SLRResearchAI")
        st.caption("Revue de littérature automatisée")
        if st.button("＋ Nouvelle analyse", type="primary", disabled=busy, key="new_btn", use_container_width=True):
            st.session_state["_new"] = True
            st.session_state.pop("_failed", None)
            st.rerun()
        runs = rs.list_runs()
        if runs:
            st.divider()
            labels: dict[str, str] = {}
            for p in runs:  # libellé -> dossier ; un libellé identique (même sujet, même minute) reçoit un suffixe
                base = label = rs.describe_run(p)
                n = 2
                while label in labels:
                    label, n = f"{base} ({n})", n + 1
                labels[label] = str(p)
            st.session_state["_history_map"] = labels
            st.selectbox("Analyses précédentes", list(labels), key="history_pick", index=None,
                         placeholder="Ouvrir une analyse…", disabled=busy, on_change=open_history)
        st.divider()
        st.caption(f"Connecté : {st.session_state.get(auth.SESSION_KEY, '')}")
        st.button("Se déconnecter", key="logout_btn", disabled=busy, on_click=logout, use_container_width=True)


# ---------------------------------------------------------------------------
# Accueil
# ---------------------------------------------------------------------------


def home() -> None:
    hero("SLRResearchAI", "Quel sujet voulez-vous explorer ?",
         "Décrivez votre sujet : des agents spécialisés cherchent la littérature, trient les sources, extraient des preuves "
         "citées mot pour mot et vérifient chaque affirmation avant de vous remettre une synthèse.")
    topic = st.text_area("Sujet de la revue", key="topic", height=110, label_visibility="collapsed",
                         placeholder=f"Ex. : {EXAMPLE_TOPIC}")
    topic_ok = len(topic.strip()) >= MIN_TOPIC_CHARS
    if topic.strip() and not topic_ok:
        st.caption(f"Décrivez votre sujet un peu plus précisément ({MIN_TOPIC_CHARS} caractères minimum).")

    key = effective_key()
    if not Settings().groq_api_key:
        st.text_input("Clé API Groq", type="password", key="api_key", placeholder="gsk_…",
                      help="Utilisée uniquement pour cette session, jamais enregistrée sur disque. Vous pouvez aussi la définir dans .env (GROQ_API_KEY).")
        key = effective_key()
    checks = cached_readiness(key)
    blocked = not all(c.ok for c in checks)
    for c in checks:
        if not c.ok:
            st.warning(f"{c.name} : {c.hint}", icon="⚠️")
    if not blocked:
        st.caption(f"🟢 Groq prêt · modèle {Settings().groq_model}")

    with st.expander("Options"):
        exclude = st.text_input("Termes à exclure (facultatif)", key="exclude_terms", placeholder="Ex. : clinical trial, medicine",
                                help="Séparés par des virgules. Les articles qui contiennent l'un de ces termes sont écartés par le filtre à règles.")
    if st.button("▶ Lancer l'analyse", type="primary", disabled=blocked or not topic_ok, key="run_btn"):
        start(dict(mode="live", topic=" ".join(topic.split()), exclude_terms=rs.split_terms(exclude), api_key=key or None))

    st.markdown("#### Comment votre analyse sera menée")
    st.caption("Sept agents travaillent l'un après l'autre ; vous suivrez chacun d'eux en direct dès le lancement.")
    st.markdown(pipeline_html(vw.pipeline_state([]), preview=True), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Résultats
# ---------------------------------------------------------------------------


def results_header(run: rs.RunData) -> None:
    prov = run.provenance
    chips = [("Terminée", "ok") if run.status == "completed" else (f"Arrêtée : {vw.STAGE_LABELS.get(run.halted_at, run.halted_at)}", "warn")]
    if prov.get("llm"):
        chips.append((f"Modèle {prov['llm']}", ""))
    if run.meta.get("duration_s") is not None:
        chips.append((vw.format_duration(run.meta["duration_s"]), ""))
    if prov.get("run_at"):
        chips.append((prov["run_at"].replace("T", " ")[:16] + " UTC", ""))
    if run.meta.get("parent"):
        chips.append(("Reprise avec une nouvelle clé" if run.meta.get("reason") == "quota"
                      else "Relancée avec validation humaine", "warn"))
        if stage := run.meta.get("resume_from"):
            chips.append((f"Reprise à l'étape {rs.STAGE_LABELS.get(stage, stage)}", ""))
    hero("Revue de littérature", run.topic, chips=chips)


def banners(run: rs.RunData) -> None:
    if flash := st.session_state.pop("_flash", None):
        st.success(flash, icon="✅")
    if run.quota:
        quota_banner(run)
    elif run.halted_at:
        st.warning(f"L'analyse s'est arrêtée à l'étape « {vw.STAGE_LABELS.get(run.halted_at, run.halted_at)} » : les étapes suivantes n'ont pas été exécutées.", icon="⛔")
    pending = run.flow.get("pending_human", 0)
    if pending:
        st.warning(f"{pending} article(s) attendent votre validation (onglet Sélection) : ils ne sont pas inclus tant que vous n'avez pas décidé.", icon="🧑‍⚖️")
    if run.flow.get("abstract_only"):
        st.warning(f"{run.flow['abstract_only']} étude(s) exploitée(s) via leur seul résumé (texte intégral indisponible) : preuves moins robustes.", icon="📄")


def kpis(run: rs.RunData) -> None:
    f = run.flow
    required = len(run.questions)
    cols = st.columns(5)
    metric(cols[0], "Articles identifiés", f.get("identified", "—"), "Avant déduplication")
    metric(cols[1], "Études retenues", f.get("included", "—"), "Retenues pour la lecture du texte intégral")
    metric(cols[2], "Preuves vérifiées", f.get("evidence_verified", "—"), "Citations retrouvées mot pour mot dans la source")
    metric(cols[3], "Questions couvertes", f"{f['rqs_with_evidence']}/{required}" if "rqs_with_evidence" in f and required else "—")
    metric(cols[4], "Fiabilité", f"{f['quality_score']:.0%}" if "quality_score" in f else "—", f"Verdict du contrôle qualité : {f.get('quality_verdict', '—')}")


def tab_report(run: rs.RunData) -> None:
    if not run.report:
        st.info("Aucun rapport pour cette analyse.")
        return
    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button("⬇ Rapport (.md)", run.report, file_name=f"rapport_{run.path.name}.md", mime="text/markdown")
    c2.download_button("⬇ Analyse complète (.zip)", rs.zip_run(run.path), file_name=f"{run.path.name}.zip", mime="application/zip")
    exports = run.exports
    if exports:
        with st.expander("Exporter les références (BibTeX, RIS, CSV)"):
            st.caption("« retenus » : articles inclus après sélection · « tous » : tous les articles identifiés.")
            mimes = {"bib": "application/x-bibtex", "ris": "application/x-research-info-systems", "csv": "text/csv"}
            cols = st.columns(3)
            for col, kind in zip(cols, ("bib", "ris", "csv")):
                for scope, label in (("included", "retenus"), ("all", "tous")):
                    name = f"references_{scope}.{kind}"
                    if name in exports:
                        col.download_button(f"⬇ {kind.upper()} — {label}", exports[name].read_bytes(), file_name=name, mime=mimes[kind], key=f"dl_{name}")
    svg = run.prisma_svg
    if svg:
        with st.expander("Diagramme de flux PRISMA 2020", expanded=True):
            show_svg(svg)
            st.download_button("⬇ Diagramme (.svg)", svg, file_name="prisma_flow.svg", mime="image/svg+xml", key="dl_prisma")
    lines = [line for line in run.report.splitlines() if "](prisma_flow.svg)" not in line]
    if lines and lines[0].startswith("# "):  # le titre est déjà dans l'en-tête
        lines = lines[1:]
    st.markdown("\n".join(lines))


def tab_search(run: rs.RunData) -> None:
    search = run.search.get("search", {})
    if not run.papers:
        st.info("Aucun résultat de recherche pour cette analyse.")
        return
    cols = st.columns(4)
    metric(cols[0], "Résultats bruts", search.get("raw_results", "—"))
    metric(cols[1], "Articles uniques", search.get("unique_results", len(run.papers)))
    metric(cols[2], "Avec résumé", sum(bool((p.get("abstract") or "").strip()) for p in run.papers))
    metric(cols[3], "Accès libre", sum(bool(p.get("open_access")) for p in run.papers))
    st.caption(f"Bases interrogées : {', '.join(search.get('sources_attempted', [])) or '—'}")
    picoc = run.plan.get("picoc")
    if picoc:
        with st.expander("Périmètre PICOC du protocole (critères d'éligibilité)"):
            st.caption("Dérivé des concepts des questions de recherche ; ★ = concept essentiel.")
            st.dataframe(vw.picoc_rows(picoc), hide_index=True)
            st.dataframe(vw.picoc_coverage_rows(picoc), hide_index=True)
    queries = search.get("queries", {})
    if queries:
        with st.expander("Requêtes envoyées à chaque base"):
            for source, query in queries.items():
                st.markdown(f"**{source}**")
                st.code(query, language="text")
    counts: dict[str, int] = {}
    for p in run.papers:
        counts[p.get("source", "?")] = counts.get(p.get("source", "?"), 0) + 1
    chart_col, table_col = st.columns([1, 3])
    with chart_col:
        st.markdown("**Par base**")
        st.bar_chart([{"Base": k, "Articles": v} for k, v in counts.items()], x="Base", y="Articles")
    with table_col:
        st.dataframe(
            vw.papers_rows(run.papers), hide_index=True,
            column_config={"Titre": st.column_config.TextColumn(width="large"), "Lien": st.column_config.LinkColumn("Lien", display_text="ouvrir")},
        )
    options = {p["id"]: f"{p['id']} — {vw.short(p['title'], 80)}" for p in run.papers}
    pick = st.selectbox("Lire la fiche d'un article", list(options), format_func=options.get, key="paper_pick")
    if st.button("Ouvrir la fiche", key="paper_open"):
        paper_dialog(run.papers_by_id[pick])


def tab_screening(run: rs.RunData) -> None:
    if not run.details:
        st.info("Détail de la sélection indisponible pour cette analyse.")
        return
    stats = next((s for s in run.stages if s.get("stage") == "TD04 screening"), {})
    cols = st.columns(5)
    metric(cols[0], "Décisions automatiques", stats.get("automatic", "—"))
    metric(cols[1], "Décisions humaines", stats.get("human", "—"))
    metric(cols[2], "À valider", stats.get("pending", "—"))
    metric(cols[3], "Accords règles / LLM", stats.get("ab_agreement", "—") if stats.get("llm_used") else "LLM non exécuté")
    metric(cols[4], "Désaccords", stats.get("ab_disagreement", "—") if stats.get("llm_used") else "—")
    if stats.get("llm_errors"):
        st.warning(f"{stats['llm_errors']} appel(s) au modèle en échec : ces articles sont renvoyés à la validation humaine plutôt que décidés sur les règles seules.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1 · Filtre à règles**  \nMots-clés du sujet et termes exclus : rapide et reproductible.")
    c2.markdown("**2 · Analyse LLM**  \nLecture sémantique du titre et du résumé, avec citation à l'appui." + ("" if stats.get("llm_used") else "  \n*(non exécutée)*"))
    c3.markdown("**3 · Arbitrage**  \nCompare les deux avis ; tout désaccord ou doute vous est soumis.")

    mode = st.radio("Afficher", ["Tous", "À arbitrer", "Désaccords", "Inclus", "Exclus"], horizontal=True, key="screen_filter")
    shown = vw.filter_details(run.details, mode)
    st.dataframe(vw.screening_rows(shown, run.papers_by_id), hide_index=True, column_config={"Titre": st.column_config.TextColumn(width="large")})
    for d in shown[:40]:
        paper = run.papers_by_id.get(d["paper_id"], {})
        with st.expander(f"{d['paper_id']} — {vw.short(paper.get('title', ''), 90)}"):
            a, b = st.columns(2)
            a.markdown(f"**Filtre à règles : {d['a_decision']}** (confiance {d['a_confidence']:.2f})")
            a.write(" ; ".join(d["a_reasons"]) or "—")
            if d.get("b_decision"):
                b.markdown(f"**Analyse LLM : {d['b_decision']}** (confiance {d['b_confidence']:.2f})")
                b.write(" ; ".join(d["b_reasons"]) or "—")
                if d.get("b_evidence"):
                    b.markdown(f'<div class="quote">{html.escape(d["b_evidence"])}</div>', unsafe_allow_html=True)
            else:
                b.markdown("**Analyse LLM : non disponible**")
            if d.get("escalation_reason"):
                st.caption(f"Pourquoi l'arbitrage : {d['escalation_reason']}")
            st.markdown(f"**Décision finale : {d.get('final_decision') or 'en attente'}** ({d.get('decided_by')})")
    arbitration(run)


def quota_banner(run: rs.RunData) -> None:
    """Quota Groq du jour épuisé : arrêt propre, reprise avec une autre clé là où l'analyse s'est arrêtée."""
    quota = run.quota
    stage = quota.get("resume_from")
    where = (f"Elle reprendra à l'étape « {rs.STAGE_LABELS.get(stage, stage)} » : ce qui précède est conservé."
             if stage else "Elle sera relancée depuis le début ; les réponses déjà obtenues sont relues du cache.")
    st.error("**Quota Groq épuisé pour aujourd'hui.** L'analyse s'est arrêtée proprement (rien n'est corrompu). "
             f"Saisissez une autre clé API Groq pour poursuivre. {where}", icon="🔑")
    with st.expander("Détail renvoyé par Groq"):
        st.code(quota.get("message", ""), language=None)
    c1, c2 = st.columns([3, 1])
    key = c1.text_input("Nouvelle clé API Groq", type="password", placeholder="gsk_…", key=f"quota_key_input_{run.path.name}",
                        label_visibility="collapsed", help="Utilisée uniquement pour cette session, jamais enregistrée sur disque.")
    if c2.button("Poursuivre avec cette clé", type="primary", disabled=not key.strip(), key=f"quota_resume_{run.path.name}"):
        st.session_state["quota_key"] = key.strip()
        options = run.meta.get("options", {})
        start(dict(
            mode=run.mode, topic=run.topic, human_decisions=run.human_decisions, parent=run.path.name, resume_from=stage,
            reason="quota", include_terms=options.get("include_terms"), exclude_terms=options.get("exclude_terms"),
            llm_screening=options.get("llm_screening", True), llm_planner=options.get("llm_planner", True),
            llm_judge=options.get("llm_judge", True), derive_concepts=options.get("derive_concepts", True),
            use_cache=options.get("use_cache", True), api_key=key.strip(),
        ))


def relaunch(run: rs.RunData) -> None:
    """Relance l'analyse avec toutes les décisions humaines en attente (sélection des études et preuves)."""
    options = run.meta.get("options", {})
    # Nouvelles décisions de sélection : on reprend au screening (même corpus) ; sinon seulement aux preuves.
    resume_from = "screening" if st.session_state.get("human_draft") else "evidence"
    merged = {**run.human_decisions, **st.session_state.get("human_draft", {})}
    evidence = list(st.session_state.get("evidence_draft", {}).values())
    st.session_state["human_draft"] = {}
    st.session_state["evidence_draft"] = {}
    start(dict(
        mode=run.mode, topic=run.topic, human_decisions=merged, evidence_decisions=evidence, parent=run.path.name, resume_from=resume_from,
        include_terms=options.get("include_terms"), exclude_terms=options.get("exclude_terms"),
        llm_screening=options.get("llm_screening", True), llm_planner=options.get("llm_planner", True),
        llm_judge=options.get("llm_judge", True), derive_concepts=options.get("derive_concepts", True),
        use_cache=options.get("use_cache", True), api_key=effective_key() or None,
    ))


def evidence_review(run: rs.RunData) -> None:
    """Humain dans la boucle du RAG : seulement les cas où le RAG se trompe probablement."""
    cases = run.review.get("cases", [])
    applied = run.review.get("applied", [])
    drafts: dict = st.session_state.setdefault("evidence_draft", {})
    if not cases and not applied:
        return
    st.markdown("#### 🧑‍⚖️ À valider : cas où le RAG se trompe probablement")
    st.caption("Seuls les cas où deux contrôles automatiques se contredisent vous sont soumis. Votre décision est "
               "mémorisée : elle n'est jamais redemandée, et elle sert à mesurer quand le RAG se trompe.")
    if not cases:
        st.success("Aucun cas à valider : le RAG a tranché seul ou s'est appuyé sur vos décisions passées.")
    for case in cases:
        draft = drafts.get(case["key"])
        with st.container(border=True):
            st.markdown(f"**{vw.REVIEW_KIND_LABELS.get(case['kind'], case['kind'])}** · {case['rq_id']} · "
                        f"{html.escape(case.get('paper_title') or case['paper_id'])} · p.{case.get('page', '?')}")
            st.caption(f"Question : {case['question']}")
            st.markdown(f'<div class="quote">{html.escape(case["quote"])}</div>', unsafe_allow_html=True)
            if case.get("proposed") and case["proposed"] != case["quote"]:
                st.caption(f"Proposé par le LLM : « {vw.short(case['proposed'], 220)} »")
            st.caption(f"{case['reason']} — Le RAG propose de **{vw.review_choice(case['rag_decision'])}** "
                       f"(confiance {case['rag_confidence']:.0%}).")
            with st.form(f"evidence_{case['key']}", border=False):
                choice = st.radio("Votre décision", ["accept", "reject"], horizontal=True, format_func=vw.review_choice,
                                  key=f"ev_choice_{case['key']}", index=None if draft is None else ["accept", "reject"].index(draft["decision"]))
                reason = st.text_input("Justification (obligatoire)", key=f"ev_reason_{case['key']}",
                                       value=draft["justification"] if draft else "")
                if st.form_submit_button("Enregistrer ma décision"):
                    if choice is None or not reason.strip():
                        st.error("Choisissez une décision et justifiez-la.")
                    else:
                        drafts[case["key"]] = vw.evidence_decision(case, choice, reason.strip(), run.path.name)
                        st.toast("Décision enregistrée : elle sera appliquée à la relance.")
    if applied:
        with st.expander(f"Cas tranchés sans vous solliciter ({len(applied)})"):
            st.dataframe(vw.applied_rows(applied), hide_index=True)
    if drafts:
        st.markdown(f"**{len(drafts)} décision(s) sur les preuves en attente d'application**")
        c1, c2 = st.columns(2)
        if c1.button("Relancer l'analyse avec mes décisions", type="primary", key="rerun_evidence"):
            relaunch(run)
        if c2.button("Effacer ces décisions", key="clear_evidence_drafts"):
            st.session_state["evidence_draft"] = {}
            st.rerun()


def rag_self_evaluation_view() -> None:
    """Auto-évaluation du RAG : ses décisions provisoires comparées aux vôtres, toutes analyses confondues."""
    metrics = rs.rag_self_evaluation()
    st.markdown("#### Auto-évaluation du RAG")
    if not metrics["decisions"]:
        st.caption("Aucune décision humaine sur les preuves pour l'instant : l'auto-évaluation commencera avec la "
                   "première validation (onglet Preuves).")
        return
    cols = st.columns(4)
    metric(cols[0], "Décisions humaines", metrics["decisions"])
    metric(cols[1], "Accord RAG / humain", vw.percent(metrics["rag_accuracy"]),
           "Part des cas où la décision provisoire du RAG était la bonne")
    metric(cols[2], "Erreurs du RAG ciblées", vw.percent(metrics["rag_error_rate"]),
           "Part des cas soumis où le RAG se trompait vraiment : plus elle est haute, mieux l'humain est sollicité à bon escient")
    metric(cols[3], "Kappa", "—" if metrics["kappa"] is None else f"{metrics['kappa']:.2f}", "Accord au-delà du hasard")
    st.dataframe(vw.self_evaluation_rows(metrics), hide_index=True)
    threshold = metrics.get("near_threshold")
    if threshold and threshold["suggested"] != threshold["current"]:
        st.info(f"Seuil suggéré pour accepter une citation presque exacte : {threshold['suggested']} (accord "
                f"{threshold['suggested_agreement']:.0%} contre {threshold['current_agreement']:.0%} au seuil actuel "
                f"{threshold['current']}, sur {threshold['decisions']} décisions).")


def arbitration(run: rs.RunData) -> None:
    st.divider()
    st.markdown("#### 🧑‍⚖️ Validation humaine")
    st.caption("Vos décisions sont rejouées dans une nouvelle analyse ; l'ancienne reste dans l'historique. Les appels déjà faits au modèle sont mis en cache : la relance est rapide.")
    drafts: dict = st.session_state.setdefault("human_draft", {})
    candidates = [d for d in run.details if d.get("needs_human")]
    others = [d for d in run.details if not d.get("needs_human")]
    if not candidates:
        st.success("Aucun article ne demande de validation.")
    for d in candidates:
        paper = run.papers_by_id.get(d["paper_id"], {})
        saved = run.human_decisions.get(d["paper_id"])
        with st.container(border=True):
            st.markdown(f"**{d['paper_id']} — {paper.get('title', '')}**")
            st.caption(f"Règles : {d['a_decision']} · LLM : {d.get('b_decision') or '—'} · état actuel : {d.get('final_decision') or 'en attente'} ({d.get('decided_by')})")
            with st.form(f"human_{d['paper_id']}", border=False):
                choice = st.radio("Décision", ["include", "exclude"], horizontal=True, key=f"choice_{d['paper_id']}",
                                  index=None if d.get("final_decision") is None else ["include", "exclude"].index(d["final_decision"]))
                reason = st.text_area("Justification (obligatoire)", key=f"reason_{d['paper_id']}", value=saved[1] if saved else "")
                if st.form_submit_button("Enregistrer ma décision"):
                    if choice is None or not reason.strip():
                        st.error("Choisissez une décision et justifiez-la.")
                    else:
                        drafts[d["paper_id"]] = (choice, reason.strip())
                        st.toast(f"Décision enregistrée pour {d['paper_id']}")
    if others:
        with st.expander("Contester une décision automatique"):
            options = {d["paper_id"]: f"{d['paper_id']} — {vw.short(run.papers_by_id.get(d['paper_id'], {}).get('title', ''), 70)} ({d['final_decision']})" for d in others}
            pid = st.selectbox("Article", list(options), format_func=options.get, key="override_pick")
            new = st.radio("Nouvelle décision", ["include", "exclude"], horizontal=True, key="override_choice")
            why = st.text_input("Justification", key="override_reason")
            if st.button("Ajouter à mes décisions", key="override_add"):
                if why.strip():
                    drafts[pid] = (new, why.strip())
                else:
                    st.error("Une justification est obligatoire.")
    if drafts:
        st.markdown("**Décisions en attente d'application**")
        st.dataframe([{"Article": k, "Décision": v[0], "Justification": v[1]} for k, v in drafts.items()], hide_index=True)
        c1, c2 = st.columns(2)
        if c1.button("Relancer l'analyse avec mes décisions", type="primary", key="rerun"):
            relaunch(run)
        if c2.button("Effacer ces décisions", key="clear_drafts"):
            st.session_state["human_draft"] = {}
            st.rerun()


def rag_behaviour_view(run: rs.RunData) -> None:
    """Suivi du RAG : indicateurs, causes de non-sélection, puis le détail de chaque couple (RQ, étude)."""
    payload = run.evidence
    if not payload.get("traces"):
        return
    st.markdown("#### Comportement du RAG")
    st.caption("Pour chaque couple (question, étude), le RAG retrouve des passages, le LLM propose des phrases, "
               "puis chaque phrase est vérifiée mot pour mot dans la source.")
    cards = vw.rag_cards(payload, repaired=run.flow.get("evidence_repaired", 0) or 0)
    for start_index in range(0, len(cards), 4):
        cols = st.columns(4)
        for col, (label, value, help_text) in zip(cols, cards[start_index:start_index + 4]):
            metric(col, label, value, help_text)
    st.caption(vw.rag_counts_line(payload))
    causes = vw.rag_cause_rows(payload)
    if causes:
        st.markdown("##### Causes de non-sélection")
        st.dataframe(causes, hide_index=True)
    st.markdown("##### Suivi par couple (question × étude)")
    result = st.selectbox("Résultat", vw.RESULT_FILTERS, key="rag_result_filter")
    titles = {p["id"]: p.get("title", p["id"]) for p in run.papers}
    rows = vw.rag_pair_rows(payload, titles, result)
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.caption("Aucun couple pour ce filtre.")


def tab_evidence(run: rs.RunData) -> None:
    items = run.evidence.get("evidence", [])
    evidence_review(run)
    rag_behaviour_view(run)
    if not items:
        st.info("Aucune preuve vérifiée pour cette analyse.")
        return
    st.markdown("#### Preuves sélectionnées")
    st.caption("Chaque citation a été retrouvée mot pour mot dans la source avant d'être acceptée.")
    grouped = vw.evidence_by_rq(items)
    questions = {q["identifier"]: q["question"] for q in run.questions}
    for rq in sorted(grouped):
        st.markdown(f"##### {rq} — {questions.get(rq, '')}")
        for e in grouped[rq]:
            with st.container(border=True):
                pill = '<span class="pill abs">résumé seul</span>' if e.get("source") == "abstract" else '<span class="pill">texte intégral</span>'
                title = html.escape(e.get("paper_title") or e["paper_id"])
                link = f' · <a href="{html.escape(e["source_url"])}" target="_blank">source</a>' if str(e.get("source_url", "")).startswith("http") else ""
                st.markdown(f'{pill}<b>{e["id"]}</b> · {title} · p.{e.get("page", "?")}{link}', unsafe_allow_html=True)
                st.markdown(f'<div class="quote">{html.escape(e.get("finding") or e.get("text", ""))}</div>', unsafe_allow_html=True)
                if e.get("limitation"):
                    st.caption(f"Limite : {e['limitation']}")
    st.markdown("#### Couverture étude × question")
    st.dataframe(vw.coverage_rows(items, sorted(questions) or sorted(grouped)), hide_index=True)
    rejected = run.evidence.get("rejected", [])
    if rejected:
        with st.expander(f"Détail brut des propositions non sélectionnées et abstentions ({len(rejected)})"):
            st.dataframe(rejected, hide_index=True)


def tab_quality(run: rs.RunData) -> None:
    history = run.quality.get("history", [])
    if not history:
        st.info("Contrôle qualité non exécuté pour cette analyse.")
        rag_self_evaluation_view()
        return
    last = history[-1]
    (st.success if last["verdict"] == "ACCEPT" else st.warning)(
        f"Verdict **{last['verdict']}** · fiabilité globale {last['score']:.0%} · {len(history)} contrôle(s) · {last.get('llm_calls', 0)} appel(s) au juge"
    )
    for key, label in [("rq_coverage", "Couverture des questions"), ("citation_validity", "Validité des citations"), ("faithfulness", "Fidélité aux preuves")]:
        st.progress(float(last[key]), text=f"{label} : {last[key]:.0%}")
    st.markdown("#### Affirmations contrôlées")
    st.dataframe(vw.findings_rows(last.get("findings", [])), hide_index=True)
    rag_self_evaluation_view()
    draft, repaired = run.writing.get("draft_report"), run.writing.get("repaired_report")
    if draft and repaired:
        rows = vw.evolution_rows(draft, repaired)
        changed = sum(r["Modifiée"] == "oui" for r in rows)
        if changed:
            st.markdown(f"#### Version initiale → version corrigée ({changed} affirmation(s) modifiée(s))")
            st.dataframe(rows, hide_index=True)
            if repaired.get("revision_notes"):
                with st.expander("Notes de correction"):
                    st.write(repaired["revision_notes"])


def tab_agents(run: rs.RunData) -> None:
    events = rs.load_events(run.path)
    if events:
        state = vw.pipeline_state(events)
        st.caption(f"Durée totale {vw.format_duration(state['elapsed'])} · {state['llm_calls']} appel(s) au modèle")
        st.markdown(pipeline_html(state, final=True), unsafe_allow_html=True)
    else:
        st.dataframe(vw.stages_rows(run.stages), hide_index=True)
    transitions = run.quality.get("transitions", [])
    if transitions:
        with st.expander("Supervision : parcours entre agents lors du contrôle qualité"):
            graph(vw.agent_graph_dot(transitions, run.quality.get("status", "")))
            st.caption("Bleu : passage normal · rouge : correction demandée ou passage répété · ×n : répétitions")
    handoffs = run.quality.get("handoffs", [])
    if handoffs:
        with st.expander("Transmissions entre agents"):
            st.dataframe([{"De": h["source"], "Vers": h["target"], "Statut": h["status"], "Budget restant": h["budget_left"], "Preuves": len(h.get("evidence_ids", []))} for h in handoffs], hide_index=True)


def tab_technical(run: rs.RunData) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Provenance**")
        st.json(run.provenance)
    with c2:
        st.markdown("**Exécution**")
        st.json(run.meta or {"info": "analyse produite en ligne de commande"})
    if run.meta.get("cache"):
        st.info(f"Cache des appels au modèle : {run.meta['cache']['summary']}", icon="💾")
    st.markdown("**Fichiers de données**")
    for file in sorted((run.path / "artifacts").glob("*.json")):
        with st.expander(file.name):
            st.code(file.read_text(encoding="utf-8")[:60000], language="json")
    st.caption(f"Dossier de l'analyse : `{run.path}`")


def results_view(current: str) -> None:
    run = rs.load_run(current)
    results_header(run)
    banners(run)
    kpis(run)
    tabs = st.tabs(["📄 Synthèse", "🔎 Sources", "✅ Sélection", "📚 Preuves", "🛡️ Fiabilité", "🤖 Agents", "⚙️ Technique"])
    for tab, render in zip(tabs, (tab_report, tab_search, tab_screening, tab_evidence, tab_quality, tab_agents, tab_technical)):
        with tab:
            render(run)


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------


def login_view() -> None:
    """Écran de connexion : l'application reste inaccessible tant que l'utilisateur n'est pas authentifié."""
    _, col, _ = st.columns([1, 1.2, 1])
    with col:
        hero("SLRResearchAI", "Connexion", "Identifiez-vous pour accéder à l'interface.")
        if problem := auth.configuration_problem():
            st.warning(problem)
        with st.form("login_form"):
            user = st.text_input("Identifiant", key="login_user")
            password = st.text_input("Mot de passe", type="password", key="login_password")
            submitted = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
        if submitted:
            if auth.check_credentials(user, password):
                st.session_state[auth.SESSION_KEY] = user.strip()
                st.session_state.pop("login_password", None)
                st.rerun()
            if wait := auth.lock_remaining(user):
                st.error(f"Trop d'échecs : identifiant bloqué, réessayez dans {wait // 60 + 1} min.")
            else:
                st.error("Identifiant ou mot de passe incorrect.")


def logout() -> None:
    st.session_state.pop(auth.SESSION_KEY, None)


def main() -> None:
    if not st.session_state.get(auth.SESSION_KEY):
        login_view()
        return
    if pending := st.session_state.pop("_pending_run", None):
        st.session_state["current_run"] = pending  # appliqué avant la création du widget
        st.session_state.pop("_new", None)
    job = st.session_state.get("_job")
    sidebar(busy=job is not None)
    if job is not None:
        live_view(job)
        return
    if failed := st.session_state.get("_failed"):
        failure_view(failed)
        return
    current = st.session_state.get("current_run")
    if st.session_state.get("_new") or not current or not Path(current).exists():
        home()
        return
    results_view(current)


main()
