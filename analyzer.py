"""Core engine: text extraction, skill extraction (spaCy rules + dictionary),
semantic matching (sentence-transformers, TF-IDF fallback), evidence classification,
coverage indicator and learning suggestions.

This tool supports preparation only. It does not predict hiring decisions.
"""
from __future__ import annotations

import io
import re
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import spacy
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans

from skills_db import SKILLS

STATUS_E = "Evidenced"
STATUS_P = "Partially evidenced"
STATUS_N = "Not evidenced"
STATUS_VALUE = {STATUS_E: 1.0, STATUS_P: 0.5, STATUS_N: 0.0}
IMPORTANCE_WEIGHT = {"Required": 1.0, "Preferred": 0.5}
LISTED_SECTIONS = {"skills"}  # a skill that only appears in a list is "listed", not "demonstrated"

# ------------------------------------------------------------------ text extraction


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        import fitz  # PyMuPDF

        with fitz.open(stream=data, filetype="pdf") as doc:
            return "\n".join(page.get_text("text") for page in doc)
    if name.endswith(".docx"):
        import docx  # python-docx

        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(", ".join(c.text.strip() for c in row.cells if c.text.strip()))
        return "\n".join(parts)
    return data.decode("utf-8", errors="ignore")


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ------------------------------------------------------------------ segmentation

HEADING_MAP = {
    # resume
    "skills": "skills", "technical skills": "skills", "key skills": "skills", "core competencies": "skills",
    "tools": "skills", "tech stack": "skills", "technical proficiency": "skills",
    "projects": "projects", "academic projects": "projects", "personal projects": "projects", "project experience": "projects",
    "experience": "experience", "work experience": "experience", "internships": "experience",
    "internship": "experience", "professional experience": "experience", "internship experience": "experience",
    "education": "education", "academics": "education", "academic background": "education",
    "certifications": "certifications", "certificates": "certifications", "courses": "certifications",
    "achievements": "achievements", "awards": "achievements", "activities": "activities",
    "extracurricular": "activities", "extracurricular activities": "activities",
    "summary": "summary", "objective": "summary", "profile": "summary", "career objective": "summary",
    # job description
    "requirements": "requirements", "qualifications": "requirements", "required skills": "requirements",
    "required qualifications": "requirements", "minimum qualifications": "requirements",
    "what we're looking for": "requirements", "who you are": "requirements", "eligibility": "requirements",
    "preferred": "preferred", "preferred qualifications": "preferred", "preferred skills": "preferred",
    "nice to have": "preferred", "good to have": "preferred", "bonus": "preferred", "bonus points": "preferred",
    "responsibilities": "responsibilities", "what you'll do": "responsibilities", "key responsibilities": "responsibilities",
    "about the role": "about", "about us": "about", "about the company": "about", "overview": "about",
    "benefits": "benefits", "perks": "benefits", "what we offer": "benefits",
}
BULLET_RE = re.compile(r"^\s*(?:[-*•▪●◦‣–—>]+|\d+[.)])\s+")
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
PREF_RE = re.compile(r"\b(preferred|nice to have|good to have|bonus|a plus|desirable|optional|added advantage|plus)\b", re.I)
CUE_RE = re.compile(r"\b(experience|knowledge|understanding|familiar\w*|ability|able to|proficien\w*|strong|capab\w*|exposure|hands-on|skills?)\b", re.I)
QUAL_TRIGGER = re.compile(r"\b(pursuing|enrolled|degree|undergraduate|final[- ]year|bachelor\w*|b\.?\s?tech|b\.\s?e\b|master\w*|m\.?\s?tech)\b", re.I)
DEGREE_RE = re.compile(
    r"(?<!\w)(b\.?\s?tech|b\.\s?e\.?|bachelor(?:'?s)?|b\.?\s?sc|bca|bba|mca|m\.?\s?tech|m\.?\s?sc|master(?:'?s)?|mba|diploma)(?!\w)", re.I)
FIELDS = {
    "Computer Science / Applications": re.compile(r"computer (science|engineering|applications)|\bcse\b|\bbca\b|\bmca\b", re.I),
    "Information Technology": re.compile(r"information technology|(?-i:\bIT\b)", re.I),
    "Data Science / AI": re.compile(r"data science|artificial intelligence|(?-i:\bAI\b)|machine learning", re.I),
    "Electronics / Electrical": re.compile(r"electronics|electrical|e&tc|entc", re.I),
    "Statistics / Mathematics": re.compile(r"statistics|mathematics|\bmaths?\b", re.I),
}


@dataclass
class Segment:
    text: str
    section: str
    heading: str = ""


def detect_heading(line: str) -> Optional[tuple]:
    norm = re.sub(r"[\s:–—\-]+$", "", line.lower()).strip()
    if norm in HEADING_MAP:
        return HEADING_MAP[norm], norm
    if line.endswith(":") and len(line.split()) <= 6:
        return "other", norm
    return None


def split_segments(text: str) -> List[Segment]:
    segs: List[Segment] = []
    section, heading = "header", ""
    for raw in text.splitlines():
        line = BULLET_RE.sub("", raw.strip()).strip()
        if not line:
            continue
        h = detect_heading(line)
        if h:
            section, heading = h
            continue
        for part in SENT_RE.split(line):
            part = part.strip()
            if len(part) > 1:
                segs.append(Segment(part, section, heading))
    return segs


# ------------------------------------------------------------------ skill extraction (spaCy rules)


class SkillExtractor:
    """Rule-based extractor: spaCy PhraseMatcher over a curated dictionary (names + aliases)."""

    def __init__(self):
        self.nlp = spacy.blank("en")  # tokenizer only; no model download needed
        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        for name, info in SKILLS.items():
            terms = {name, *info["aliases"]}
            self.matcher.add(name, [self.nlp.make_doc(t) for t in terms])

    def find(self, text: str) -> List[str]:
        doc = self.nlp.make_doc(text)
        spans = filter_spans(self.matcher(doc, as_spans=True))  # longest match wins
        found: "OrderedDict[str, None]" = OrderedDict()
        for sp in sorted(spans, key=lambda s: s.start):
            found[sp.label_] = None
        return list(found)


# ------------------------------------------------------------------ semantic similarity


class Embedder:
    """Sentence-BERT embeddings; falls back to TF-IDF cosine if the model is unavailable."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", use_transformer: bool = True):
        self.backend = "tfidf"
        self.model = None
        self.error = ""
        if use_transformer:
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(model_name)
                self.backend = "sbert"
            except Exception as exc:  # offline, not installed, etc.
                self.error = f"{type(exc).__name__}: {exc}"

    def similarity(self, queries: List[str], corpus: List[str]) -> np.ndarray:
        if not queries or not corpus:
            return np.zeros((len(queries), len(corpus)))
        if self.backend == "sbert":
            q = self.model.encode(queries, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            c = self.model.encode(corpus, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            return q @ c.T
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True).fit(queries + corpus)
            return cosine_similarity(vec.transform(queries), vec.transform(corpus))
        except ValueError:
            return np.zeros((len(queries), len(corpus)))


# ------------------------------------------------------------------ analysis


def _ev(segs, sim=None):
    out, seen = [], set()
    for s in segs:
        if s.text in seen:
            continue
        seen.add(s.text)
        d = {"text": s.text, "section": s.section}
        if sim is not None:
            d["similarity"] = round(float(sim), 2)
        out.append(d)
    return out


def _classify_skill(skill, resume_hits, sem_score, sem_seg, t_high, t_low):
    info = SKILLS[skill]
    hits = resume_hits.get(skill, [])
    demo = [h for h in hits if h.section not in LISTED_SECTIONS]
    listed = [h for h in hits if h.section in LISTED_SECTIONS]
    related = [(r, resume_hits[r]) for r in info["related"] if resume_hits.get(r)]
    sem_ev = _ev([sem_seg], sem_score) if sem_seg is not None else []

    if demo:
        return STATUS_E, "Mentioned in a project, experience or other resume sentence.", _ev(demo[:2])
    if listed:
        if sem_score >= t_high:
            return STATUS_E, f"Listed in Skills and a project/experience sentence matches closely (similarity {sem_score:.2f}).", _ev(listed[:1]) + sem_ev
        return STATUS_P, "Listed in the Skills section, but no project or experience line shows it being used. Add a one-line example.", _ev(listed[:1])
    if sem_score >= t_high:
        return STATUS_E, f"No literal mention, but a resume sentence is semantically very close (similarity {sem_score:.2f}).", sem_ev
    if related:
        names = ", ".join(r for r, _ in related[:3])
        return STATUS_P, f"Related skill(s) found: {names}. These are not the same skill, so evidence is partial.", _ev(related[0][1][:1])
    if sem_score >= t_low:
        return STATUS_P, f"A resume sentence is loosely related (similarity {sem_score:.2f}).", sem_ev
    return (STATUS_N,
            "No mention or close match in the supplied text. This does NOT prove you lack the skill; it only means this resume does not show it.",
            [])


def _fields_in(text: str) -> set:
    return {name for name, rx in FIELDS.items() if rx.search(text)}


def analyze(resume_text: str, jd_text: str, extractor: SkillExtractor, embedder: Embedder,
            t_high: float = 0.55, t_low: float = 0.35) -> dict:
    r_segs = split_segments(clean_text(resume_text))
    j_segs = split_segments(clean_text(jd_text))

    resume_hits: Dict[str, List[Segment]] = defaultdict(list)
    for s in r_segs:
        for sk in extractor.find(s.text):
            resume_hits[sk].append(s)

    # ---- requirements from the job description
    jd_skills: "OrderedDict[str, dict]" = OrderedDict()
    used = set()
    for i, s in enumerate(j_segs):
        found = extractor.find(s.text)
        if found:
            used.add(i)
        imp = "Preferred" if (s.section == "preferred" or PREF_RE.search(s.text)) else "Required"
        for sk in found:
            if sk not in jd_skills:
                jd_skills[sk] = {"sentence": s.text, "importance": imp}
            elif imp == "Required" and jd_skills[sk]["importance"] == "Preferred":
                jd_skills[sk] = {"sentence": s.text, "importance": imp}

    qual_seg = None
    for i, s in enumerate(j_segs):
        if i not in used and QUAL_TRIGGER.search(s.text):
            qual_seg = s
            used.add(i)
            break

    text_reqs = []
    for i, s in enumerate(j_segs):
        if i in used or s.section in {"about", "responsibilities", "benefits"}:
            continue
        n = len(s.text.split())
        if 4 <= n <= 35 and CUE_RE.search(s.text):
            text_reqs.append(s)
        if len(text_reqs) >= 8:
            break

    # ---- semantic matching (resume sentences that describe use, i.e. not the skills list)
    corpus_segs = [s for s in r_segs if s.section not in LISTED_SECTIONS and len(s.text.split()) >= 3]
    skill_names = list(jd_skills)
    queries = []
    for sk in skill_names:
        al = SKILLS[sk]["aliases"][:3]
        queries.append(f"Experience using {sk}" + (f", also called {', '.join(al)}" if al else ""))
    queries += [s.text for s in text_reqs]
    sims = embedder.similarity(queries, [s.text for s in corpus_segs])

    def best(i):
        if sims.shape[1] == 0:
            return 0.0, None
        j = int(sims[i].argmax())
        return float(sims[i, j]), corpus_segs[j]

    rows = []
    for i, sk in enumerate(skill_names):
        score, seg = best(i)
        status, reason, evidence = _classify_skill(sk, resume_hits, score, seg, t_high, t_low)
        rows.append({"requirement": sk, "kind": "skill", "category": SKILLS[sk]["category"],
                     "importance": jd_skills[sk]["importance"], "jd_context": jd_skills[sk]["sentence"],
                     "status": status, "reason": reason, "evidence": evidence,
                     "learn": SKILLS[sk]["learn"]})

    for k, s in enumerate(text_reqs):
        score, seg = best(len(skill_names) + k)
        imp = "Preferred" if (s.section == "preferred" or PREF_RE.search(s.text)) else "Required"
        if score >= t_high:
            status, reason = STATUS_E, f"A resume sentence closely matches this requirement (similarity {score:.2f})."
        elif score >= t_low:
            status, reason = STATUS_P, f"A resume sentence is loosely related (similarity {score:.2f})."
        else:
            status, reason = STATUS_N, "No close match in the supplied text. This does not prove the ability is absent."
        rows.append({"requirement": s.text, "kind": "statement", "category": "Other requirement", "importance": imp,
                     "jd_context": s.text, "status": status, "reason": reason,
                     "evidence": _ev([seg], score) if (seg is not None and score >= t_low) else [],
                     "learn": ["Search for tutorials or small projects that demonstrate this requirement."]})

    if qual_seg is not None:
        deg_segs = [s for s in r_segs if DEGREE_RE.search(s.text)]
        edu_segs = [s for s in r_segs if s.section == "education"]
        jd_fields = _fields_in(qual_seg.text)
        res_fields = _fields_in(" ".join(s.text for s in deg_segs + edu_segs))
        if not deg_segs:
            status, reason, ev = STATUS_N, "No degree or programme found in the resume text.", []
        elif not jd_fields or (jd_fields & res_fields):
            status, reason, ev = STATUS_E, "A degree/programme matching the requirement appears in the resume.", _ev(deg_segs[:1])
        else:
            status, reason, ev = STATUS_P, "A degree is listed, but the field of study does not clearly match the one requested.", _ev(deg_segs[:1])
        rows.insert(0, {"requirement": "Qualification: " + qual_seg.text, "kind": "qualification",
                        "category": "Qualification", "importance": "Required", "jd_context": qual_seg.text,
                        "status": status, "reason": reason, "evidence": ev,
                        "learn": ["State your degree, branch, year and expected graduation clearly in the Education section."]})

    # ---- coverage indicator (explainable weighted average)
    num = den = 0.0
    for r in rows:
        w = IMPORTANCE_WEIGHT[r["importance"]]
        num += w * STATUS_VALUE[r["status"]]
        den += w
    coverage = round(100 * num / den, 1) if den else 0.0
    counts = {s: sum(1 for r in rows if r["status"] == s) for s in (STATUS_E, STATUS_P, STATUS_N)}

    # ---- learning plan
    order = {"Required": 0, "Preferred": 1}
    plan = []
    for r in sorted(rows, key=lambda r: (order[r["importance"]], r["status"] != STATUS_N)):
        if r["status"] == STATUS_E:
            continue
        tip = ("Add one resume line showing where you used it (what you built, tools, outcome)."
               if r["status"] == STATUS_P else
               "If you already have this skill, add it with a concrete example. If not, learn it via the topics below and build a mini-project.")
        plan.append({"requirement": r["requirement"], "importance": r["importance"], "status": r["status"],
                     "topics": r["learn"], "tip": tip})

    # ---- resume profile
    profile_skills = []
    for sk, hs in resume_hits.items():
        profile_skills.append({"skill": sk, "category": SKILLS[sk]["category"], "mentions": len(hs),
                               "demonstrated": any(h.section not in LISTED_SECTIONS for h in hs)})
    profile = {
        "skills": sorted(profile_skills, key=lambda d: (d["category"], d["skill"])),
        "qualifications": [s.text for s in r_segs if DEGREE_RE.search(s.text)],
        "projects": [s.text for s in r_segs if s.section == "projects"],
        "experience": [s.text for s in r_segs if s.section == "experience"],
    }
    return {"coverage": coverage, "counts": counts, "requirements": rows, "plan": plan, "profile": profile,
            "backend": embedder.backend, "disclaimer": "Preparation aid only; not a hiring prediction."}


# ------------------------------------------------------------------ evaluation (precision / recall)


def extract_all(text: str, extractor: SkillExtractor) -> set:
    out = set()
    for s in split_segments(clean_text(text)):
        out.update(extractor.find(s.text))
    return out


def evaluate_samples(samples: List[dict], extractor, embedder, t_high=0.55, t_low=0.35) -> dict:
    tp = fp = fn = 0
    s_ok = s_total = 0
    rows = []
    for smp in samples:
        stp = sfp = sfn = 0
        for text, gold in ((smp["resume"], set(smp["gold_resume_skills"])), (smp["jd"], set(smp["gold_jd_skills"]))):
            pred = extract_all(text, extractor)
            stp += len(pred & gold); sfp += len(pred - gold); sfn += len(gold - pred)
        tp += stp; fp += sfp; fn += sfn
        res = analyze(smp["resume"], smp["jd"], extractor, embedder, t_high, t_low)
        got = {r["requirement"]: r["status"] for r in res["requirements"] if r["kind"] == "skill"}
        exp = smp.get("expected_status", {})
        ok = sum(1 for k, v in exp.items() if got.get(k) == v)
        s_ok += ok; s_total += len(exp)
        rows.append({"sample": smp["id"],
                     "precision": round(stp / (stp + sfp), 3) if stp + sfp else 0.0,
                     "recall": round(stp / (stp + sfn), 3) if stp + sfn else 0.0,
                     "status_correct": f"{ok}/{len(exp)}"})
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "status_accuracy": round(s_ok / s_total, 3) if s_total else 0.0, "rows": rows}
