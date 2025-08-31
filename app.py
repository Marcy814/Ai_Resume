from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from services.parsing import read_any
from services.scoring import compute_ats_scores
from services.star_service import star_insights, keyword_sentences, star_table_from_resume
from services.ats_vendor import parse_resume_affinda, parse_jd_affinda

# ---------- Boot ----------
load_dotenv(dotenv_path=Path(__file__).parent / ".env")
st.set_page_config(page_title="Resume Assistant", page_icon=" ", layout="wide")

# ---------- CSS ----------
st.markdown("""
<style>
.main .block-container { padding-top: 1.0rem; padding-bottom: 2.0rem; }
h1, h2, h3 { color: #0B5ED7; }
.card {
  border: 1px solid #DCE3F0; border-radius: 12px; padding: 1rem 1.25rem;
  background: #FFFFFF; box-shadow: 0 1px 2px rgba(13,110,253,0.05); margin-bottom: 1rem;
}
.pill { display:inline-block; padding:.25rem .6rem; border-radius:999px; margin:.2rem .35rem .2rem 0; font-size:.9rem; }
.pill-green { background:#E8F5E9; color:#2E7D32; border:1px solid #C8E6C9; }
.pill-red   { background:#FFF3E0; color:#E65100; border:1px solid #FFE0B2; }
.muted { color:#5C6B80; }
.hint { font-size:.92rem; color:#46618A; background:#F6FAFF; border:1px dashed #D1E3FF; padding:.6rem .8rem; border-radius:10px; }
.metric-label { font-weight:600; color:#334155; margin:.25rem 0; }
.small { font-size:.92rem; color:#4a5b75; }
</style>
""", unsafe_allow_html=True)

# ---------- i18n ----------
LANG = st.sidebar.radio("UI Language / Langue", ["Français", "English"], horizontal=True)

T = {
    "Français": {
        "title": "Resume Analyzer 2.0",
        "caption": "Comparez votre CV à une offre : similarité TF-IDF, similarité sémantique (OpenAI), couverture des mots-clés, conseils STAR et parsing ATS (Affinda).",
        "upload_cv": " Votre CV (PDF/DOCX/TXT)",
        "upload_jd": " Offre d’emploi (description du poste)",
        "jd_paste_label": "… ou collez le texte complet de l’offre ci-dessous",
        "start": " Démarrer l’analyse",
        "overview": "Overview",
        "keywords": "Mots-clés",
        "star": "Conseils STAR",
        "ats": "ATS (Affinda)",
        "summary": "Résumé & explications",
        "tfidf": "TF-IDF",
        "coverage": "Couverture",
        "semantic": "Sémantique",
        "global": "Score global",
        "explain_tfidf": "Similarité de vocabulaire (cosinus sur vecteurs TF-IDF).",
        "explain_sem": "Similarité de sens (cosinus sur embeddings OpenAI).",
        "explain_cov": "Part des mots-clés importants du poste présents dans votre CV.",
        "explain_glob": "Moyenne pondérée des trois métriques (réglages internes).",
        "present": "Présents ",
        "missing_top": "Manquants ⚠ (Top)",
        "missing_help": "Astuce : insérez les manquants (si vrais) dans vos puces.",
        "missing_sentences": "Exemples de phrases (avec les mots manquants)",
        "star_what": "Qu’est-ce que STAR ? Situation • Tâche • Action • Résultat.",
        "star_table": "STAR (exemple détaillé depuis votre CV)",
        "star_rewrite": "Puces réécrites (alignées au poste)",
        "ats_actions": "Que faire maintenant (à partir de l’extraction ATS) ?",
        "export": "⬇ Export JSON",
        "jd_404": "Parsing détaillé de l’offre indisponible sur votre plan Affinda (404). L’analyse continue avec le texte de l’offre.",
        "no_text": "—",
    },
    "English": {
        "title": "Resume Analyzer 2.0",
        "caption": "Match your resume to a JD: TF-IDF similarity, semantic similarity (OpenAI), keyword coverage, STAR coaching, and ATS parsing (Affinda).",
        "upload_cv": " Your Resume (PDF/DOCX/TXT)",
        "upload_jd": "Job Description (role text)",
        "jd_paste_label": "… or paste the full job description below",
        "start": " Run analysis",
        "overview": "Overview",
        "keywords": "Keywords",
        "star": "STAR Coaching",
        "ats": "ATS (Affinda)",
        "summary": "Summary & explanations",
        "tfidf": "TF-IDF",
        "coverage": "Coverage",
        "semantic": "Semantic",
        "global": "Overall score",
        "explain_tfidf": "Vocabulary similarity (cosine over TF-IDF vectors).",
        "explain_sem": "Meaning similarity (cosine over OpenAI embeddings).",
        "explain_cov": "Share of important job keywords found in your resume.",
        "explain_glob": "Weighted average of the three metrics (internal settings).",
        "present": "Covered ",
        "missing_top": "Missing ⚠ (Top)",
        "missing_help": "Tip: weave missing keywords into bullets you truly own.",
        "missing_sentences": "Sentence examples (with missing keywords)",
        "star_what": "What is STAR? Situation • Task • Action • Result.",
        "star_table": "STAR (detailed example from your resume)",
        "star_rewrite": "Rewritten bullets (JD-aligned)",
        "ats_actions": "What to do next (based on ATS extraction)?",
        "export": "⬇ Export JSON",
        "jd_404": "Fine-grained JD parsing not available on your Affinda plan (404). Analysis falls back to your JD text.",
        "no_text": "—",
    },
}[LANG]

# ---------- Header ----------
st.title(T["title"])
st.caption(T["caption"])

# ---------- Inputs ----------
colL, colR = st.columns(2)
with colL:
    cv_file = st.file_uploader(T["upload_cv"], type=["pdf", "docx", "txt"])
with colR:
    jd_file = st.file_uploader(T["upload_jd"], type=["pdf", "docx", "txt"])

jd_paste = st.text_area(T["jd_paste_label"], height=160)

cv_text = ""
jd_text = ""

if cv_file:
    try:
        cv_text = read_any(cv_file)
    except Exception as e:
        st.error(f"CV error: {e}")

if jd_file:
    try:
        jd_text = read_any(jd_file)
    except Exception as e:
        st.error(f"JD error: {e}")

if jd_paste.strip():
    jd_text = jd_paste

can_start = bool(cv_text and jd_text)
start = st.button(T["start"], type="primary", disabled=not can_start)

# ---------- Tabs ----------
tab1, tab2, tab3, tab4 = st.tabs([T["overview"], T["keywords"], T["star"], T["ats"]])

def _pct(x: float) -> int:
    try:
        return int(max(0, min(100, round(x * 100))))
    except Exception:
        return 0

def _progress(label: str, value: float, explain: str):
    p = _pct(value)
    st.markdown(f"<div class='metric-label'>{html.escape(label)}: <b>{p}%</b></div>", unsafe_allow_html=True)
    st.progress(p, text=explain)

def _badges(items: list[str], kind: str = "green"):
    if not items:
        st.write(T["no_text"]); return
    cls = "pill-green" if kind == "green" else "pill-red"
    html_badges = "".join(f"<span class='pill {cls}'>{html.escape(w)}</span>" for w in items)
    st.markdown(html_badges, unsafe_allow_html=True)

if start and can_start:
    # ---------- Affinda parse (CV) ----------
    cv_bytes = cv_file.getvalue()
    with st.spinner("Parsing CV via Affinda…"):
        aff_cv = parse_resume_affinda(cv_bytes, cv_file.name)

    # ---------- Affinda parse (JD) — gère 404 proprement ----------
    aff_jd = None
    if jd_text.strip():
        try:
            with st.spinner("Parsing JD via Affinda…"):
                aff_jd = parse_jd_affinda(jd_text)
            if aff_jd is None:
                st.info(T["jd_404"])
        except Exception:
            st.info(T["jd_404"])

    # ---------- Scoring (toujours % et affichés) ----------
    ats = compute_ats_scores(cv_text, jd_text, weights={"similarity": 0.4, "coverage": 0.4, "semantic": 0.2})

    with tab1:
        st.subheader(T["summary"])
        c1, c2 = st.columns(2)
        with c1:
            _progress(T["tfidf"], ats["similarity"], T["explain_tfidf"])
            _progress(T["coverage"], ats["coverage"], T["explain_cov"])
        with c2:
            _progress(T["semantic"], ats["semantic"], T["explain_sem"])
            _progress(T["global"], ats["base_score"], T["explain_glob"])

        st.download_button(
            label=T["export"],
            data=json.dumps(ats, ensure_ascii=False, indent=2),
            file_name="resume_report.json",
            mime="application/json",
        )

    with tab2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"### {T['present']}")
        _badges(ats.get("covered", []), kind="green")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"### {T['missing_top']}")
        missing = ats.get("missing", [])[:30]
        _badges(missing, kind="red")
        st.markdown(f"<div class='small'>{T['missing_help']}</div>", unsafe_allow_html=True)
        # Phrases auto-générées qui incluent les mots manquants
        examples = keyword_sentences(missing, jd_text, language=("fr" if LANG == "Français" else "en"))
        if examples:
            st.markdown(f"#### {T['missing_sentences']}")
            for ex in examples:
                st.write(f"• {ex}")
        st.markdown("</div>", unsafe_allow_html=True)

    with tab3:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"**{T['star_what']}**")
        # STAR détaillé depuis le CV
        st.markdown(f"### {T['star_table']}")
        st_star = star_table_from_resume(cv_text, jd_text, language=("fr" if LANG == "Français" else "en"))
        if st_star:
            if st_star.get("situation"): st.write(f"**S** — {st_star['situation']}")
            if st_star.get("task"):      st.write(f"**T** — {st_star['task']}")
            actions = st_star.get("actions", [])
            if actions:
                st.write("**A** —")
                for a in actions: st.write(f"• {a}")
            if st_star.get("result"):    st.write(f"**R** — {st_star['result']}")
            if st_star.get("rewritten_bullet"):
                st.markdown(f"**{T['star_rewrite']}**")
                st.write(f"• {st_star['rewritten_bullet']}")

        # Bullets STAR globales (3)
        star = star_insights(cv_text, jd_text, language=("fr" if LANG == "Français" else "en"))
        bullets = star.get("bullet_examples", [])
        if bullets:
            st.markdown("**+ 3 bullets supplémentaires :**")
            for b in bullets: st.write(f"• {b}")
        suggs = star.get("suggestions", [])
        if suggs:
            st.markdown("**Suggestions :**")
            for s in suggs: st.write(f"- {s}")
        st.markdown("</div>", unsafe_allow_html=True)

    with tab4:
        # Affichage clair d’Affinda (CV) + (JD si dispo)
        st.markdown("### Affinda — CV")
        st.json(aff_cv)
        st.markdown("### Affinda — Offre")
        if aff_jd is not None:
            st.json(aff_jd)
        else:
            st.write(T["no_text"])

        # Actions concrètes post-ATS (guidance utilisateur)
        st.markdown("### " + T["ats_actions"])
        tips = [
            "Vérifiez que vos coordonnées, liens et localisation sont correctement reconnus (corrigez l’en-tête si besoin).",
            "Regroupez vos compétences techniques en 5-8 lignes thématiques (langages, frameworks, data, devops).",
            "Alignez vos expériences aux missions/qualifs de l’offre (reformulez avec les mots exacts du JD).",
            "Quantifiez 1–2 résultats par expérience (%, temps gagné, défauts réduits, utilisateurs touchés).",
            "Ajoutez 2–3 mots-clés manquants dans des puces où vous avez la preuve (projet, cours, side-project).",
        ] if LANG == "Français" else [
            "Check contacts/links/location are correctly parsed (fix header if needed).",
            "Group technical skills into 5-8 themed lines (languages, frameworks, data, devops).",
            "Align experiences to JD responsibilities/requirements (reuse exact JD wording).",
            "Quantify 1–2 results per experience (%/time saved/defects reduced/users reached).",
            "Weave 2–3 missing keywords into bullets you can prove (project, course, side-project).",
        ]
        for t in tips:
            st.write(f"- {t}")

else:
    st.info("➡️ " + ("Ajoutez un **CV** et une **offre** (fichier **ou** texte), puis cliquez sur *Démarrer l’analyse*."
                     if LANG == "Français" else
                     "Add a **resume** and a **job description** (file **or** pasted text), then click *Run analysis*."))
