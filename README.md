# 🎓 Uni & Behörden Assistant

[![ci](https://github.com/sarpesh8055/-uni-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/sarpesh8055/-uni-assistant/actions/workflows/ci.yml)

**🚀 Live demo: https://7ft3w7mmikjqyxjp8kdnwj.streamlit.app** (free tier: may take a minute to wake up)

A multilingual (German/English) RAG assistant that answers questions about German university
regulations and administrative documents, **with source citations**.

**Stack:** Python · PyMuPDF · sentence-transformers (multilingual-e5) · BM25 · hybrid search (RRF) · multi-query · web fallback · OpenAI-compatible LLM / Ollama · FastAPI · Streamlit · MCP · Docker

```
PDFs ──► ingest.py ──► chunks.jsonl ──► index.py ──► embeddings + BM25
                                                          │
 question ──► retrieve.py (hybrid search) ◄───────────────┘
                  │
                  ▼
            generate.py (LLM + citations) ──► api.py (FastAPI) ──► ui.py (Streamlit)
                  │
            eval/run_eval.py (Hit@k, MRR)
```

---

## Step-by-step guide

### Step 0 — Setup (15 min)

```bash
cd uni-assistant
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then open .env and add your API key
```

**No API key?** Use a free local model:
install [Ollama](https://ollama.com), run `ollama pull llama3.1`, and use "Option B" in `.env`.

Create a GitHub repo now and commit after every step. A clean commit history looks good to employers.

### Step 1 — Collect documents (`src/download.py`)

```bash
python -m src.download
```
This downloads 50 public sources from Paderborn University and its Studierendenwerk into `data/raw/`:
- **19 PDFs**: general and special examination provisions for the Electrical Systems Engineering master v3
  (official German versions **and** English translations), the September 2024 amendment, the module handbook,
  transition rules v2 → v3, PAUL guides, thesis submission, the enrolment regulations (Einschreibungsordnung 2026),
  the International Office's enrolment manual, arrival guides (SS 26 and WS 26/27) and Q&A after arrival,
  the form for withdrawing from an exam because of illness, and the library's info flyers (DE and EN).
- **31 web pages** (saved as `.html`): re-registration and fees, semester and lecture dates, PAUL deadlines,
  international enrolment, health insurance, leave semester (Beurlaubung), de-registration (Exmatrikulation),
  changing programme, the International Office's pages on finances, housing, visa/first steps and formalities,
  working while studying, exam withdrawal (Prüfungsrücktritt), library opening hours and borrowing, uni account,
  Wi-Fi and IT services (ZIM), German courses (ZfS), the semester ticket (AStA), counselling (ZSB), and the
  Studierendenwerk's Mensa, BAföG and dormitory pages. Some facts (the current semester fee, this semester's
  dates, opening hours) only exist as web pages. `ingest.py` keeps the page's `<main>` content and cites it as a web page.

The sources are not committed to git; the script makes the corpus reproducible.

👉 *Learn:* the German original and the English reading version are **not identical**. The English one already
includes the 2024 amendment. Real document collections have versions, and your assistant has to cite the right one.

### Step 2 — Ingest (`src/ingest.py`)

```bash
python -m src.ingest
```
Open `data/processed/chunks.jsonl` and **read some chunks**. Are they clean? Do any sentences get cut in half?
👉 *Learn:* why chunk size and overlap matter, and why metadata (source, page, language) matters for citations.

### Step 3 — Index (`src/index.py`)

```bash
python -m src.index
```
👉 *Learn:* dense embeddings (meaning) vs. BM25 (exact keywords like "§ 12" or "ECTS"). Read why
e5 models need the `query:` / `passage:` prefixes.

### Step 4 — Retrieve (`src/retrieve.py`)

```bash
python -m src.retrieve "Wie oft darf ich eine Prüfung wiederholen?"
python -m src.retrieve "How often can I retake an exam?"
```
Do both languages find the same chunks? That's multilingual retrieval working.
👉 *Learn:* Reciprocal Rank Fusion, a simple way to merge two rankings.

### Step 5 — Generate answers (`src/generate.py`)

```bash
python -m src.generate "What do I need for re-registration?"
```
Then ask something that is **not** in your documents. It should say "I couldn't find this".
Hallucination control has three layers, cheapest first:
1. **Retrieval gate**: if no chunk is similar enough (`MIN_DENSE_SCORE`), refuse *without calling the LLM*.
2. **Prompt**: answer only from the numbered sources, or reply `NOT_FOUND`.
3. **Citation check**: an answer that cites no valid source is rejected. Only sources the answer actually cites are returned, each with its page and a snippet.

👉 *Learn:* grounding, citations and hallucination control.

### Step 6 — API + UI (`src/api.py`, `src/ui.py`)

```bash
uvicorn src.api:app --reload        # terminal 1 → open http://localhost:8000/docs
streamlit run src/ui.py             # terminal 2
```
👉 *Learn:* REST APIs, Pydantic validation and separating backend from frontend.

### Step 7 — Evaluate (`eval/run_eval.py`) ⭐ most important

1. Edit `eval/questions.jsonl`. Write **30–50 real questions**. For each one, note the PDF **and page** that contains the answer.
   Make ~20% of them **unanswerable** (`"expected_source": null`). They test whether the assistant refuses honestly.
2. Run `python -m eval.run_eval` (free, no LLM). You get:
   - **Hit@5 doc / Hit@5 page / MRR**: does retrieval find the right document, and the right page?
   - **Abstention**: the best similarity score for answerable vs. unanswerable questions. Set `MIN_DENSE_SCORE` in `.env` to a value between the two groups.
3. Run `python -m eval.run_eval --answers` for the full pipeline (uses the LLM): refusal rate, false-refusal rate and citation accuracy.
4. Run experiments, changing **one thing at a time**. Each run prints its README row:
   ```bash
   python -m eval.run_eval --name baseline
   python -m eval.run_eval --mode dense  --name dense-only
   python -m eval.run_eval --mode sparse --name bm25-only
   CHUNK_SIZE=500 python -m src.ingest && python -m src.index && python -m eval.run_eval --name chunk-500
   ```
   | Experiment | Hit@5 doc | Hit@5 page | MRR | Refuses unanswerable | False refusals |
   |---|---|---|---|---|---|
   | Baseline (800 chars, e5-small, hybrid, gate 0.83) | 97% | 92% | 0.842 | 43% | 0% |
   | Dense only (no BM25) | 95% | 79% | 0.834 | – | – |
   | BM25 only | 97% | 79% | 0.752 | – | – |
   | Chunk size 500 | | | | | |
   | `intfloat/multilingual-e5-base` | | | | | |
   | + Reranker `mmarco-mMiniLMv2-L12` (small, multilingual) | 100% | 89% | 0.857 | 43% | 0% |
   | + Reranker `bge-reranker-v2-m3` (568M params) | not run: out of memory on a 4 GB RAM laptop | | | | |
   | **19 sources** (+ enrolment, fees, dates, health insurance), 50 questions | 96% | 89% | 0.822 | 40% | 0% |
   | **25 sources** (+ leave semester, de-registration, programme change, finances, housing, visa), 56 questions | 94% | 88% | 0.804 | 40% | 0% |
   | + max 3 chunks per document in the top 5 (`MAX_PER_SOURCE=3`) | 96% | 90% | 0.809 | 40% | 0% |

   First rows measured on 11 Uni Paderborn ESE v3 PDFs and 45 questions (38 answerable, 7 unanswerable), retrieval only.
   Reranker takeaway: the small reranker finds the right *document* more often but the right *page* less often,
   and adds several seconds per question on CPU, so it stays **off** by default (`RERANKER=` in `.env`).
   The large one needs ~2.3 GB for the weights alone; measure it on a machine with more RAM
   (e.g. Google Colab) before deciding.

   End-to-end with the LLM (`--answers`, Groq `openai/gpt-oss-120b`):

   | Run | Refuses unanswerable | False refusals | Citation accuracy | Wrong-language answers |
   |---|---|---|---|---|
   | First run | 100% | 37% | 96% | several |
   | + citation-format fix, explicit answer language, precedence rule in prompt | 100% | 8% | 91% | 0 |
   | 19 sources, previous chunk of the same page added to each hit, 50 questions | 80% | 11% | 97.5% | 0 |

   The last row is measured on a bigger, partly different question set: 4 questions labelled "not in the
   documents" became answerable when the new sources arrived (semester fee, health insurance, leave semester,
   Deutschlandticket), and 5 questions were added. Lessons:
   - **Context beats chunk tuning.** "How many times can I attempt an exam?" was refused because the hit began
     mid-rule: "three. Deviating from this…". Re-chunking at sentence ends didn't fix it (the full rule then ranked
     #155). Giving the LLM the previous chunk of the same page did: answered with the right citation, no change to retrieval.
   - **More documents, more competition.** Some exam-rule questions now lose top-5 slots to the new enrolment
     guides. English questions answered only on German web pages are the weakest spot (keyword search can't match).
   - **The one unanswerable question it answered** ("documents to *extend* a residence permit") used the list for
     the *first* residence permit, a near-miss the faithfulness judge can't catch: the sentence is on the page.

   The first run's 37% false refusals were mostly a bug: the model cites as `【1】`, the parser only accepted `[1]`.
   Remaining errors (6 of 45): 3 false refusals; "thesis language" is a retrieval miss (the special-provisions page
   is not in the top 5, so the model follows the general rule); "thesis length" had the right page at rank 3 but the
   model used the general provisions' 900-hour workload instead of "120 pages"; "time until thesis grade" was
   answered with an inference the sources don't state. Next steps: reranker, and an answer-faithfulness check.

   Faithfulness judge (`python -m eval.judge_saved eval/results/faithfulness-llm.json`, judge `gpt-oss-20b`):

   | Judged answers | Supported | Flagged | Flags that were justified | False refusals if enforced |
   |---|---|---|---|---|
   | 35 | 89% | 4 | 3 of 4 (incl. both wrong thesis answers) | 18% (vs. 8% without) |

   Decision: `FAITHFULNESS_CHECK=report`. The UI shows a "partly unverified" warning instead of refusing,
   because enforcing would block correct answers too. Lessons:
   - A first run flagged 17/35 answers. Cause: a bug of mine (the judge saw the cited sources renumbered,
     so `[5]` pointed at nothing). Measuring in report mode before enforcing caught it.
   - LLM-as-judge measures **faithfulness, not correctness**: it misses answers that quote the wrong rule
     ("grades within ten weeks" is a real sentence, but about credit transfer). Hand-written labels catch those.
   - Groq free tier: 200k tokens/day per model, about 60-70 answers/day with `gpt-oss-120b`.
     The judge runs on a different model so it has its own quota.

   Paste this table into your README. **It's the strongest part of your portfolio.**

Unit tests (no models or API key needed): `pip install -r requirements-dev.txt && pytest`.

### Step 7b — Typos, the web and MCP (`src/query.py`, `src/web.py`, `src/mcp_server.py`)

Three additions, each switched on in `.env` and each unit-tested with fakes:

**1. Multi-query (`MULTI_QUERY=on`).** A friend asked *"wie oft darf ich ein prüfnug wiederhohlen"* and
got a wrong answer: the typos changed the keywords BM25 searches for and lowered the cosine score, so the
general provisions ("depends on the programme") outranked the page that says "three attempts".
Now one small LLM call first rewrites the question, and every version is searched; RRF fuses all their rankings:
```
wie oft darf ich ein prüfnug wiederhohlen        (original, always kept)
Wie oft darf ich eine Prüfung wiederholen?       (spelling fixed)
How many times am I allowed to repeat an exam?   (translated: the documents exist in DE and EN)
Prüfungswiederholung Anzahl Versuche             (keywords with the official terms)
```
A chunk's `dense_score` is its best cosine over all versions, so a typo can't push a covered question under
the gate. If the rewrite fails (quota, network), the original question alone is used.
Measure it: `python -m eval.run_eval --questions eval/typo_questions.jsonl --multi-query` (16 misspelled
versions of eval questions, same expected pages):

| Typo questions (16) | Hit@5 doc | Hit@5 page | MRR |
|---|---|---|---|
| multi-query off | 100% | 81% | 0.745 |
| **multi-query on** (rewrites by `gpt-oss-20b`) | 100% | **94%** | **0.865** |

The normal 56 questions are unchanged with one query (96% / 90% / 0.809): `search_many` with one version
is the old search. End-to-end, "prüfnug wiederhohlen" went from a wrong answer to "three attempts" with the
right page, and "was brauch ich fur die rueckmeldung" from a refusal to an answer. The cost: one small LLM
call per question (about 0.5–2 s on Groq's free tier; not included in the ms/question above).

**2. Web fallback (`WEB_FALLBACK=on`).** If the documents don't cover a question ("Wann hat die Mensa
geöffnet?"), the assistant searches the web (DuckDuckGo, no API key), keeps **only pages on `WEB_DOMAINS`**
(default `uni-paderborn.de, stwpb.de`), downloads them, and answers from them with the same gate, prompt,
citation check and judge. The UI labels these answers *"🌐 Not in the official documents"* and links each
web source. Not used for "unfaithful" refusals (the documents covered it; the web would only hide a bad
answer), never used by the eval, and it sends the question to the search engine.

**3. MCP server.** [MCP](https://modelcontextprotocol.io) lets an AI app such as Claude Desktop or Claude Code
call outside tools. `src/mcp_server.py` offers three: `ask` (full pipeline), `search_documents` (passages
with file and page, no LLM) and `list_sources`. Register it once (absolute paths):
```bash
claude mcp add uni-assistant -- C:\path\to\uni-assistant\.venv\Scripts\python.exe C:\path\to\uni-assistant\src\mcp_server.py
```
Claude Desktop: add the same command under `mcpServers` in `claude_desktop_config.json`.

### Step 8 — Level up (weeks 4–6)

Do these in order. Each one is a resume bullet:

1. **Reranker.** After hybrid search, re-score the top 20 with `CrossEncoder("BAAI/bge-reranker-v2-m3")` from sentence-transformers and keep the top 5. Measure the change in Step 7.
2. **Answer evaluation.** Use [RAGAS](https://docs.ragas.io) to score *faithfulness* and *answer relevancy*, not only retrieval.
3. **Agent with tools.** Use [LangGraph](https://langchain-ai.github.io/langgraph/) and give the LLM tools: `search_documents`, `calculate_deadline(date, days)`, `draft_email(to, topic)`. Learn tool/function calling.
4. **Observability.** Add [Langfuse](https://langfuse.com) (free tier) to trace every request: retrieved chunks, latency and token cost.
5. **Vector DB.** Replace the numpy index with Qdrant (`docker run -p 6333:6333 qdrant/qdrant`).
6. **Docker.** After building the index, run `docker compose up --build` (API on :8000, UI on :8501).
7. **CI.** `.github/workflows/ci.yml` already runs the unit tests. Extend it to run `python -m eval.run_eval --min-hit 0.8`, so CI fails if retrieval quality drops.
8. **Deploy.** Put it on Hugging Face Spaces or Render, and record a 2-minute demo video for LinkedIn.

---

## Deployment

**Streamlit Community Cloud (free):** `streamlit_app.py` runs everything in one process
(`UI_BACKEND=local`) and builds the index on the first start (about 3-5 minutes).
Set the Groq key etc. under *App settings → Secrets* (TOML), never in the code.

**Docker (any host with ~2 GB RAM):** `docker compose up --build` → UI on :7860, API on :8000.
The image downloads the documents and builds the index at build time.
`python -m deploy.hf_space` deploys the same image to a Hugging Face Space
(Docker Spaces need a PRO account since 2026).

Limits of the free demo: Groq's free tier allows about 200k tokens per day per model
(roughly 60-70 answers with `gpt-oss-120b`); after that the app shows a "quota used up" message.

## Interview questions you should be able to answer after this project

- Why hybrid search instead of only embeddings?
- How did you choose chunk size? (Answer with your eval table!)
- How do you stop the model from hallucinating?
- How would you scale this to 1 million documents?
- What does your system cost per 1,000 questions?
