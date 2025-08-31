from __future__ import annotations

"""
Application Streamlit (UI) — propre et minimaliste.

Objectif :
- L'utilisateur charge son CV et une offre (fichier ou texte collé).
- L'app affiche : similarité TF-IDF, similarité sémantique (OpenAI), couverture mots-clés,
  propositions STAR et parsing ATS (Affinda).
- Tous les scores sont présentés en pourcentage, avec une brève explication.

Points d’attention :
- Pas d’émojis. Interface sobre.
- Les explications sont visibles directement sous chaque métrique.
- Le .env réel ne doit **jamais** être commit (utiliser .env.example). Voir README.
"""

import html
import json
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from parsing import read_any
from scoring import compute_ats_scores
from star_service import star_insights, keyword_sentences, star_table_from_resume
from ats_vendor import parse_resume_affinda, parse_jd_affinda

# -------- Boot --------
# Charge les variables d'environnement depuis .env, si présent (non requis en production docker/CI)
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# Config Streamlit : titre et thème sobres.
st.set_page_config(page_title="Resume Analyzer 2.0", page_icon=" ", layout="wide")

# -------- Styles (CSS) --------
st.markdown(
    """
<style>
.main .block-container { padding-top: 1rem; padding-bottom: 2rem; max-width: 1200px; }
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
""",
    unsafe_allow_html=True,
)

# -------- Langues --------
LANG = st.sidebar.radio("Langue / Language", ["Français", "English"], horizontal=True)

T = {
    "Français": {
        "title": "Resume Analyzer 2.0",
        "caption": "Comparez votre CV à une offre : similarité TF-IDF, similarité sémantique (OpenAI), couverture des mots-clés, conseils STAR et parsing ATS (Affinda).",
        "upload_cv": "Votre CV (PDF / DOCX / TXT)",
        "upload_jd": "Offre d’emploi (description du poste)",
        "jd_paste_label": "… ou collez le texte complet de l’offre ci-dessous",
        "start": "Démarrer l’analyse",
        "overview": "Aperçu",
        "keywords": "Mots-clés",
        "star": "Conseils STAR",
        "ats": "ATS (Affinda)",
        "summary": "Résumé et explications",
        "tfidf": "Similarité TF-IDF",
        "coverage": "Couverture mots-clés",
        "semantic": "Similarité sémantique",
        "global": "Score global",
        "explain_tfidf": "Compare le vocabulaire entre CV et offre (cosinus sur vecteurs TF-IDF).",
        "explain_sem": "Compare le sens (cosinus sur embeddings OpenAI).",
        "explain_cov": "Part des mots-clés importants du poste présents dans le CV.",
        "explain_glob": "Moyenne pondérée : TF-IDF × w1 + Couverture × w2 + Sémantique × w3.",
        "present": "Couvert",
        "missing_top": "Manquants (Top)",
        "missing_help": "Astuce : insérez les manquants (si c’est vrai) dans des puces concrètes.",
        "missing_sentences": "Exemples de phrases intégrant les mots manquants",
        "star_what": "Méthode STAR : Situation, Tâche, Action, Résultat.",
        "star_table": "Exemple STAR détaillé (extrait de votre CV)",
        "star_rewrite": "Exemples de réécriture alignés sur l’offre",
        "ats_actions": "Et maintenant (d’après l’extraction ATS) :",
        "export": "Exporter le rapport (JSON)",
        "jd_404": "L’analyse détaillée de l’offre (Affinda) n’est pas disponible sur votre plan (404). On continue avec le texte collé.",
        "no_text": "—",
        "start_hint": "Ajoutez un CV et une offre (fichier ou texte), puis lancez l’analyse.",
    },
    "English": {
        "title": "Resume Analyzer 2.0",
        "caption": "Match your resume to a job description: TF-IDF similarity, semantic similarity (OpenAI), keyword coverage, STAR coaching, and ATS parsing (Affinda).",
        "upload_cv": "Your Resume (PDF / DOCX / TXT)",
        "upload_jd": "Job Description (role text)",
        "jd_paste_label": "… or paste the full job description below",
        "start": "Run analysis",
        "overview": "Overview",
        "keywords": "Keywords",
        "star": "STAR Coaching",
        "ats": "ATS (Affinda)",
        "summary": "Summary and explanations",
        "tfidf": "TF-IDF similarity",
        "coverage": "Keyword coverage",
        "semantic": "Semantic similarity",
        "global": "Overall score",
        "explain_tfidf": "Compares vocabulary overlap (cosine over TF-IDF vectors).",
        "explain_sem": "Compares meaning (cosine over OpenAI embeddings).",
        "explain_cov": "Share of important JD keywords found in the resume.",
        "explain_glob": "Weighted average: TF-IDF × w1 + Coverage × w2 + Semantic × w3.",
        "present": "Covered",
        "missing_top": "Missing (Top)",
        "missing_help": "Tip: weave missing keywords into bullets you truly own.",
        "missing_sentences": "Example sentences using missing keywords",
        "star_what": "STAR method: Situation, Task, Action, Result.",
        "star_table": "Detailed STAR example (from your resume)",
        "star_rewrite": "JD-aligned rewrite examples",
        "ats_actions": "What to do next (based on ATS extraction):",
        "export": "Export report (JSON)",
        "jd_404": "Fine-grained JD parsing (Affinda) not available on your plan (404). Using pasted JD text.",
        "no_text": "—",
        "start_hint": "Add a resume and a job description (file or pasted text), then run the analysis.",
    },
}[LANG]

# -------- Header --------
st.title(T["title"])
st.caption(T["caption"])

# -------- Inputs --------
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
        st.error(f"Erreur CV : {e}" if LANG == "Français" else f"CV error: {e}")

if jd_file:
    try:
        jd_text = read_any(jd_file)
    except Exception as e:
        st.error(f"Erreur offre : {e}" if LANG == "Français" else f"JD error: {e}")

if jd_paste.strip():
    jd_text = jd_paste

can_start = bool(cv_text and jd_text)
start = st.button(T["start"], type="primary", disabled=not can_start)

# -------- Tabs --------
tab1, tab2, tab3, tab4 = st.tabs([T["overview"], T["keywords"], T["star"], T["ats"]])

def _pct(x: float) -> int:
    """Convertit une valeur [0..1] en pourcentage entier [0..100]."""
    try:
        return int(max(0, min(100, round(x * 100))))
    except Exception:
        return 0

def _progress(label: str, value: float, explain: str):
    """Affiche un label en gras avec % puis une barre de progression avec un texte d’explication."""
    p = _pct(value)
    st.markdown(f"<div class='metric-label'>{html.escape(label)} : <b>{p}%</b></div>", unsafe_allow_html=True)
    st.progress(p, text=explain)

def _badges(items: list[str], kind: str = "green"):
    """Affiche une liste de mots sous forme de badges colorés (vert=présents, orange=manquants)."""
    if not items:
        st.write(T["no_text"])
        return
    cls = "pill-green" if kind == "green" else "pill-red"
    html_badges = "".join(f"<span class='pill {cls}'>{html.escape(w)}</span>" for w in items)
    st.markdown(html_badges, unsafe_allow_html=True)

if start and can_start:
    # ---- Parsing ATS via Affinda (CV) ----
    cv_bytes = cv_file.getvalue()
    with st.spinner("Parsing CV via Affinda…" if LANG == "English" else "Analyse du CV via Affinda…"):
        aff_cv = parse_resume_affinda(cv_bytes, cv_file.name)

    # ---- Parsing ATS via Affinda (JD) — tolère 404 ----
    aff_jd = None
    if jd_text.strip():
        try:
            with st.spinner("Parsing JD via Affinda…" if LANG == "English" else "Analyse de l’offre via Affinda…"):
                aff_jd = parse_jd_affinda(jd_text)
            if aff_jd is None:
                st.info(T["jd_404"])
        except Exception:
            st.info(T["jd_404"])

    # ---- Scoring (en %) avec explications courtes sous chaque métrique) ----
    ats = compute_ats_scores(
        cv_text,
        jd_text,
        weights={"similarity": 0.4, "coverage": 0.4, "semantic": 0.2},
    )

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
        # Phrases automatiques (si OPENAI_API_KEY présent)
        examples = keyword_sentences(missing, jd_text, language=("fr" if LANG == "Français" else "en"))
        if examples:
            st.markdown(f"#### {T['missing_sentences']}")
            for ex in examples:
                st.write(f"- {ex}")
        st.markdown("</div>", unsafe_allow_html=True)

    with tab3:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"**{T['star_what']}**")
        st.markdown(f"### {T['star_table']}")
        st_star = star_table_from_resume(cv_text, jd_text, language=("fr" if LANG == "Français" else "en"))
        if st_star:
            if st_star.get("situation"):
                st.write(f"S : {st_star['situation']}")
            if st_star.get("task"):
                st.write(f"T : {st_star['task']}")
            actions = st_star.get("actions", [])
            if actions:
                st.write("A :")
                for a in actions:
                    st.write(f"- {a}")
            if st_star.get("result"):
                st.write(f"R : {st_star['result']}")
            if st_star.get("rewritten_bullet"):
                st.markdown(f"**{T['star_rewrite']}**")
                st.write(f"- {st_star['rewritten_bullet']}")

        # Trois propositions STAR synthétiques
        star = star_insights(cv_text, jd_text, language=("fr" if LANG == "Français" else "en"))
        bullets = star.get("bullet_examples", [])
        if bullets:
            for b in bullets:
                st.write(f"- {b}")
        suggs = star.get("suggestions", [])
        if suggs:
            st.markdown("Suggestions :")
            for s in suggs:
                st.write(f"- {s}")
        st.markdown("</div>", unsafe_allow_html=True)

    with tab4:
        st.markdown("### Affinda — CV")
        st.json(aff_cv)
        st.markdown("### Affinda — Offre")
        if aff_jd is not None:
            st.json(aff_jd)
        else:
            st.write(T["no_text"])

        st.markdown("### " + T["ats_actions"])
        tips = (
            [
                "Vérifiez l’en-tête (coordonnées, liens) et corrigez si nécessaire.",
                "Groupez vos compétences techniques en 5–8 lignes thématiques.",
                "Réécrivez vos expériences en reprenant les termes précis de l’offre.",
                "Quantifiez 1–2 résultats par expérience.",
                "Ajoutez 2–3 mots-clés manquants que vous pouvez réellement justifier.",
            ]
            if LANG == "Français"
            else [
                "Check header (contacts, links) and fix if needed.",
                "Group technical skills into 5–8 themed lines.",
                "Rewrite experiences reusing exact JD wording.",
                "Quantify 1–2 results per experience.",
                "Add 2–3 missing keywords you can actually back up.",
            ]
        )
        for t in tips:
            st.write(f"- {t}")

else:
    st.info(T["start_hint"])
