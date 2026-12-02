# AI-Based Resume and Skill-Gap Analyser (Internship Readiness)

Streamlit web app. Upload a resume (PDF/DOCX/TXT), paste or upload an internship job description, and get:
a requirement checklist (Evidenced / Partially evidenced / Not evidenced), evidence snippets, an explainable
coverage indicator, a resume profile and learning suggestions. Preparation aid only; not a hiring predictor.

## Run
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Opens at http://localhost:8501. First run downloads `all-MiniLM-L6-v2` (~90 MB, internet needed once).
If the model cannot load, the app automatically falls back to scikit-learn TF-IDF similarity (shown in the sidebar).
Needs ~8 GB RAM, no GPU.

## Evaluate (precision / recall)
```bash
python evaluate.py            # add --no-sbert to test the TF-IDF fallback
```
Or use the **Evaluation** tab. Add your own labelled resume/JD pairs in `samples/labels.json` (+ text files).

## Files
- `app.py` – Streamlit UI  |  `analyzer.py` – extraction, matching, classification  |  `skills_db.py` – editable skill dictionary
- `evaluate.py`, `samples/` – labelled test set

## Extending
Add skills in `skills_db.py` (`_add(name, category, aliases, learn_topics, related)`); thresholds are adjustable in the sidebar.
