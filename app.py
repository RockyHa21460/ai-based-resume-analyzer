"""Streamlit website: AI-Based Resume and Skill-Gap Analyser for Internship Readiness.
Run:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from analyzer import (STATUS_E, STATUS_N, STATUS_P, Embedder, SkillExtractor, analyze, evaluate_samples,
                      extract_text)
from evaluate import SAMPLES, load_samples

st.set_page_config(page_title="Resume & Skill-Gap Analyser", page_icon="🎯", layout="wide")

ICON = {STATUS_E: "🟢", STATUS_P: "🟡", STATUS_N: "🔴"}
st.markdown("""
<style>
.block-container {padding-top: 2rem;}
.quote {border-left: 4px solid #8884; padding: .4rem .8rem; margin: .3rem 0; border-radius: 4px; background: #8881;}
.small {font-size: .85rem; opacity: .75;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading skill extractor…")
def get_extractor():
    return SkillExtractor()


@st.cache_resource(show_spinner="Loading sentence-transformer model (first run downloads ~90 MB)…")
def get_embedder(model_name, use_sbert):
    return Embedder(model_name, use_sbert)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    use_sbert = st.checkbox("Semantic matching (sentence-transformers)", value=True,
                            help="Recognises variants such as 'ML' vs 'machine learning'. Falls back to TF-IDF if unavailable.")
    model_name = st.text_input("Embedding model", "sentence-transformers/all-MiniLM-L6-v2")
    embedder = get_embedder(model_name, use_sbert)
    if embedder.backend == "sbert":
        st.success("Backend: Sentence-BERT")
        d_hi, d_lo = 0.55, 0.35
    else:
        st.warning("Backend: TF-IDF fallback" + (f"\n\n{embedder.error[:160]}" if embedder.error else ""))
        d_hi, d_lo = 0.33, 0.17
    t_high = st.slider("'Evidenced' similarity threshold", 0.10, 0.95, d_hi, 0.01)
    t_low = st.slider("'Partial' similarity threshold", 0.05, 0.90, d_lo, 0.01)
    if t_low >= t_high:
        st.error("Partial threshold must be lower than the evidenced threshold.")
    st.caption("Thresholds only affect semantic (non-literal) matches. Literal skill mentions are matched by dictionary rules.")
    st.divider()
    st.caption("Preparation aid only. It does **not** predict hiring decisions, and 'Not evidenced' is not proof that you lack a skill.")


# ---------------------------------------------------------------- inputs
st.title("🎯 AI-Based Resume and Skill-Gap Analyser")
st.caption("Internship readiness checklist: compare a student resume with an internship job description, see the evidence, and get learning suggestions.")


def load_sample(i):
    items = load_samples()
    st.session_state.resume_mode = "Paste text"
    st.session_state.jd_mode = "Paste text"
    st.session_state.resume_paste = items[i]["resume"]
    st.session_state.jd_paste = items[i]["jd"]


sc1, sc2, _ = st.columns([1, 1, 4])
sc1.button("Load sample 1 (Data Science)", on_click=load_sample, args=(0,))
sc2.button("Load sample 2 (Frontend)", on_click=load_sample, args=(1,))

c1, c2 = st.columns(2)


def get_input(col, label, key, allowed):
    with col:
        st.subheader(label)
        mode = st.radio("Input method", ["Upload file", "Paste text"], horizontal=True, key=f"{key}_mode", label_visibility="collapsed")
        if mode == "Upload file":
            f = st.file_uploader(f"Upload {label.lower()} ({', '.join(allowed)})", type=allowed, key=f"{key}_file")
            if f is not None:
                try:
                    return extract_text(f.name, f.getvalue())
                except Exception as exc:
                    st.error(f"Could not read file: {exc}")
            return ""
        return st.text_area(f"Paste {label.lower()} text", height=300, key=f"{key}_paste")


resume_text = get_input(c1, "Resume", "resume", ["pdf", "docx", "txt"])
jd_text = get_input(c2, "Job description", "jd", ["pdf", "docx", "txt"])

if st.button("🔍 Analyse", type="primary", disabled=t_low >= t_high):
    if len(resume_text.strip()) < 30 or len(jd_text.strip()) < 30:
        st.error("Please provide both a resume and a job description (at least a few lines each).")
    else:
        with st.spinner("Analysing…"):
            st.session_state.result = analyze(resume_text, jd_text, get_extractor(), embedder, t_high, t_low)

res = st.session_state.get("result")

# ---------------------------------------------------------------- results
tab_check, tab_profile, tab_plan, tab_eval, tab_about = st.tabs(
    ["✅ Requirement checklist", "👤 Resume profile", "📚 Learning plan", "📊 Evaluation", "ℹ️ About & method"])

with tab_check:
    if not res:
        st.info("Add a resume and a job description, then click **Analyse**.")
    else:
        st.progress(min(res["coverage"] / 100, 1.0), text=f"Skill-coverage indicator: {res['coverage']}%")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Coverage indicator", f"{res['coverage']}%")
        m2.metric("🟢 Evidenced", res["counts"][STATUS_E])
        m3.metric("🟡 Partially evidenced", res["counts"][STATUS_P])
        m4.metric("🔴 Not evidenced", res["counts"][STATUS_N])
        st.caption("How it is computed: Evidenced = 1, Partial = 0.5, Not evidenced = 0; Required items weigh 1, Preferred items 0.5. "
                   "It describes how well *this resume text* shows the listed requirements. It is not a hiring score.")

        df = pd.DataFrame([{"Status": f"{ICON[r['status']]} {r['status']}", "Requirement": r["requirement"], "Type": r["category"],
                            "Importance": r["importance"], "Why": r["reason"]} for r in res["requirements"]])
        shown = st.multiselect("Filter by status", [STATUS_E, STATUS_P, STATUS_N], default=[STATUS_E, STATUS_P, STATUS_N])
        st.dataframe(df[df["Status"].str.contains("|".join(shown))] if shown else df.iloc[0:0], use_container_width=True, hide_index=True)

        st.subheader("Evidence snippets")
        for status in (STATUS_E, STATUS_P, STATUS_N):
            items = [r for r in res["requirements"] if r["status"] == status]
            if not items:
                continue
            st.markdown(f"#### {ICON[status]} {status} ({len(items)})")
            for r in items:
                with st.expander(f"{r['requirement']}  ·  {r['importance']}"):
                    st.markdown(f"**Job description says:** {r['jd_context']}")
                    st.markdown(f"**Explanation:** {r['reason']}")
                    for ev in r["evidence"]:
                        sim = f" · similarity {ev['similarity']}" if "similarity" in ev else ""
                        st.markdown(f"<div class='quote'>“{ev['text']}”<div class='small'>Resume section: {ev['section']}{sim}</div></div>",
                                    unsafe_allow_html=True)
                    if not r["evidence"]:
                        st.markdown("<span class='small'>No supporting snippet found in the supplied text.</span>", unsafe_allow_html=True)

        d1, d2, _ = st.columns([1, 1, 4])
        d1.download_button("⬇️ Checklist (CSV)", df.to_csv(index=False).encode("utf-8"), "skill_gap_checklist.csv", "text/csv")
        d2.download_button("⬇️ Full report (JSON)", json.dumps(res, indent=2, ensure_ascii=False).encode("utf-8"),
                           "skill_gap_report.json", "application/json")

with tab_profile:
    if not res:
        st.info("Run an analysis to see the extracted profile.")
    else:
        p = res["profile"]
        st.subheader("Skills found in the resume")
        if p["skills"]:
            st.dataframe(pd.DataFrame([{"Skill": s["skill"], "Category": s["category"], "Mentions": s["mentions"],
                                        "Used in project/experience": "Yes" if s["demonstrated"] else "Listed only"} for s in p["skills"]]),
                         use_container_width=True, hide_index=True)
        else:
            st.write("No dictionary skills detected.")
        a, b, c = st.columns(3)
        with a:
            st.subheader("Qualifications")
            for t in p["qualifications"] or ["None detected"]:
                st.markdown(f"- {t}")
        with b:
            st.subheader("Project experience")
            for t in p["projects"] or ["None detected (use a 'Projects' heading)"]:
                st.markdown(f"- {t}")
        with c:
            st.subheader("Work / internship experience")
            for t in p["experience"] or ["None detected (use an 'Experience' heading)"]:
                st.markdown(f"- {t}")

with tab_plan:
    if not res:
        st.info("Run an analysis to get learning suggestions.")
    elif not res["plan"]:
        st.success("Every requirement is evidenced in this resume text. Nothing to learn from this comparison.")
    else:
        st.write("Suggestions for requirements that are only partly evidenced or not evidenced (Required items first).")
        for item in res["plan"]:
            with st.expander(f"{ICON[item['status']]} {item['requirement'][:90]}  ·  {item['importance']}"):
                st.markdown("**Suggested topics**")
                for t in item["topics"]:
                    st.markdown(f"- {t}")
                st.markdown(f"**Why/How:** {item['tip']}")

with tab_eval:
    st.write("Measures the extractor against a small, manually labelled set (`samples/labels.json`). "
             "Metrics: precision/recall/F1 of skill extraction (within the dictionary vocabulary) and accuracy of requirement statuses.")
    up = st.file_uploader("Optional: your own labelled set (same format as samples/labels.json, with 'resume' and 'jd' text fields inline)",
                          type=["json"])
    if st.button("Run evaluation"):
        try:
            samples = json.loads(up.getvalue()) if up else load_samples()
            out = evaluate_samples(samples, get_extractor(), embedder, t_high, t_low)
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Precision", out["precision"]); e2.metric("Recall", out["recall"])
            e3.metric("F1", out["f1"]); e4.metric("Status accuracy", out["status_accuracy"])
            st.dataframe(pd.DataFrame(out["rows"]), use_container_width=True, hide_index=True)
            st.caption(f"Backend: {embedder.backend}. Recommendation correctness/usefulness is checked manually (see About).")
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")

with tab_about:
    st.markdown("""
**Objective.** Extract skills, qualifications and project experience from a student resume, compare them with an internship job description,
classify each requirement as *evidenced*, *partially evidenced* or *not evidenced*, and suggest relevant learning topics with an explanation.

**Method (hybrid, transparent).**
1. Extract text from PDF (PyMuPDF), DOCX (python-docx) or pasted text; clean and split into sections/sentences.
2. Identify skills with spaCy `PhraseMatcher` rules over a curated dictionary (names + aliases, e.g. *ML*, *sklearn*).
3. Compare requirements with the resume. Literal use in a project/experience sentence → **Evidenced**; only in a skills list, a related skill, or a
   moderately similar sentence (Sentence-BERT embeddings, scikit-learn TF-IDF fallback) → **Partially evidenced**; nothing found → **Not evidenced**.
4. Show evidence snippets, an explainable coverage indicator, and learning topics for the gaps.

**Limitations.** Dictionary coverage is finite; PDFs with unusual layouts may extract imperfectly; semantic thresholds are tunable heuristics.
*Not evidenced* only means the supplied text does not show it. The tool supports preparation and **does not predict hiring decisions**.

**Future scope.** Multilingual resumes, ESCO taxonomy, verified course links, privacy safeguards, larger and more diverse evaluation data.
Resumes you upload are processed in memory for this session and are not stored by the app.
""")
