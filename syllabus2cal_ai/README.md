# Syllabus2Cal AI (Verified Deadline Extraction)

A fully working, resume-worthy **AI + reliability** version of the project:

- Upload course outline PDF/text
- Retrieves likely "Assessment / Schedule" sections
- Uses an LLM **(optional but recommended)** to extract deadlines into **strict JSON**
- Verifies each extracted event has **evidence in the document** (reduces hallucinations)
- Human review UI + export to `.ics`
- Includes an **evaluation script** to measure extraction quality against gold labels (F1 / date accuracy / hallucination rate)

> Works without an LLM (rules-only mode), but the "AI-intern impressive" version uses an LLM with verification + evaluation.

---

## What you need to provide
1) **An LLM API key** (any provider you can call from Python).  
   - Set `LLM_MODE=mock` to run without a key (rules-only).
   - Set `LLM_MODE=openai_compatible` to call an OpenAI-compatible chat endpoint (you supply the base URL + key).

2) **A few syllabi/course outlines (PDFs)** (start with 10; 30–100 is ideal).

3) **Gold labels** for evaluation (a simple JSON file per syllabus). A template is included in `data/gold/template.json`.

---

## Quickstart

### 1) Create a venv + install
```bash
cd syllabus2cal_ai/backend
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Run backend
```bash
uvicorn app:app --reload
```

Open the app at:
- http://127.0.0.1:8000/

### 3) Optional: enable LLM extraction
Set env vars (examples):
```bash
export LLM_MODE=openai_compatible
export LLM_API_KEY="YOUR_KEY"
export LLM_BASE_URL="https://YOUR-ENDPOINT/v1"
export LLM_MODEL="gpt-4.1-mini"   # example model name; depends on your provider
```

If you don't set these, it runs in `mock` mode and still works.

---

## Evaluation (AI-intern part)
Put PDFs in `data/samples/` and gold JSON labels in `data/gold/` with matching stem names.

Example:
- `data/samples/CPSC505.pdf`
- `data/gold/CPSC505.json`

Run:
```bash
python -m syllabus2cal.eval --samples_dir ../data/samples --gold_dir ../data/gold
```

It prints:
- extraction precision/recall/F1 (event-level match)
- date accuracy
- hallucination rate
- missed-event rate
