# LegalizeAI

LegalizeAI is a retrieval-augmented legal information assistant focused on Pakistani law. It searches the Constitution of Pakistan and Pakistan Penal Code, preserves page-level sources, categorizes queries, and refuses unsupported or unrelated requests.

> **Disclaimer:** LegalizeAI provides general legal information, not legal advice. It does not create a lawyer-client relationship. Consult a qualified lawyer in Pakistan for advice about your circumstances.

## Capabilities

- Page citations in the form `[Constitution.pdf, p. 12]` and `[Pakistan Penal Code.pdf, p. 37]`
- Four query categories: `constitutional`, `criminal`, `procedural`, and `out-of-scope`
- Grounded synthesis with explicit abstention when retrieved evidence is insufficient
- Reproducible retrieval precision, answer faithfulness, citation-support, and refusal tests
- Gradio interface with the disclaimer visible before a user submits a question
- Explicit single-question retrieval: prior messages remain visible but do not affect later answers

## Run locally

Requires Python 3.10+, `Constitution.pdf`, `Pakistan Penal Code.pdf`, and API keys for Groq and Exa.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```

Use the project virtual environment instead of a shared global Python
installation. The pinned Gradio and Hugging Face Hub versions avoid the
`HfFolder` import incompatibility.

Open `http://127.0.0.1:7860`.

## Evaluation

Run deterministic tests without API calls:

```powershell
python -m unittest discover -s tests -v
python evaluation.py --dataset evaluation_dataset.json --output evaluation_results.json
```

`retrieval_precision_at_k` measures the fraction of retrieved document-page pairs labeled relevant. `answer_faithfulness` is a conservative lexical-support score between the answer and retrieved passages. `citations_supported` rejects citations to pages that were not retrieved, while `unsupported_answer_passed` checks that hallucination probes receive an abstention or scope refusal.

The included dataset is a smoke-test fixture, not a benchmark claim. `expert_review_questions.json` adds 40 candidate questions across eight risk areas. Its source labels are deliberately blank and every record is marked `pending_expert_review`; a Pakistani lawyer or law student must validate the expected provisions and pages before it can be used as a reliability benchmark.

## Deployment

The app is compatible with a standard Python host or Hugging Face Spaces. Configure `GROQ_API_KEY` and `EXA_API` as platform secrets; never commit `.env` or `.env.local`.

**Public demo:** Not yet deployed. Do not present the project as publicly available until the instance has been checked for citations, refusal behavior, categories, answer quality, disclaimer placement, and generic error handling.

## Repository consolidation

Use **`Legalize-AI`** as the definitive repository name. After its history and files have been verified:

1. Push this project to `HashirLodhi/Legalize-AI`.
2. Archive `HashirLodhi/Legalize_AI` and replace its description/README with a pointer to the definitive repository.
3. Update profile pins, deployment settings, and external links.

Keeping the old repository archived preserves links and commit history while making the canonical project unambiguous.

**Status:** The local remote already points to `HashirLodhi/Legalize-AI`. Archiving and redirecting `Legalize_AI` still requires GitHub repository administration access.

## Repository metadata

- Suggested description: `Grounded legal-information RAG for Pakistani constitutional and criminal law.`
- Website: use the verified public demo URL after deployment
- Topics: `rag`, `legal-ai`, `pakistan-law`, `langchain`, `chromadb`, `llm`, `gradio`, `python`

## Project layout

| Path | Purpose |
|---|---|
| `app.py` | Gradio UI and visible safety notice |
| `query_classifier.py` | Deterministic scope/category routing |
| `ingestion.py` | PDF loading with one-based page metadata |
| `rag_engine.py` | Local retrieval prompt and page citations |
| `search_engine.py` | Grounded web synthesis and unsupported-answer guard |
| `evaluation.py` | Quality metrics and evaluation runner |
| `expert_review_questions.json` | 40-question candidate set awaiting legal expert labels |
| `tests/test_quality.py` | Hallucination, citation, category, and metric tests |

## Author

Muhammad Hashir Lodhi — [GitHub](https://github.com/HashirLodhi) · [LinkedIn](https://www.linkedin.com/in/hashir-lodhi/)
