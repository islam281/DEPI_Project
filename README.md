# NATEQ (ناطق)

NATEQ is an Arabic assistant for one book at a time. You upload a book, ask questions in Arabic by text or by voice, and get answers taken only from that book, with the page and passage behind every claim. If the book does not support an answer, NATEQ says so instead of guessing.

Arabic documentation: [README_AR.md](README_AR.md).

## What it is

NATEQ is a **single-agent LangGraph workflow**, not a multi-agent system and not an autonomous agent:

- One graph with fixed steps: route → rewrite → retrieve → write → check citations → judge → (repair once) → quality check → answer.
- Retrieval is **forced** on every book question. The tool call is built in code; the model cannot skip it.
- Every model output is strict, schema-validated JSON.
- A second model (the judge) checks each claim against the cited passages, alongside deterministic guards. At most one repair is allowed; otherwise the answer is partial or an honest refusal.

## Features

- Grounded chat with page citations, and chapter-scoped questions from reading mode
- Book upload from the web app (text PDFs, or prepared page JSON), with chapter detection and live progress
- Reading mode with the original text by chapter
- Voice: ask by speaking (speech-to-text), listen to answers (local Arabic voice), and a hands-free conversation mode
- Long-term memory (phase 1) behind a personal key: saved conversations, reading position and preferences across devices. Memory is stored only; the agent does not use it in answers yet.

## Architecture

```text
Book (PDF / JSON)
  → pages → chapters (layout-based, no model) → parent chunks 2,000 chars → child chunks 400 chars
  → Chroma (BAAI/bge-m3 vectors) + Arabic BM25
Question
  → LangGraph agent: route → rewrite → forced retrieval
       retrieval: dense top 20 + BM25 up to 5 → cross-encoder rerank → top 5 passages
                  → focused parent context (≤ 4,500 chars)
  → writer LLM (RAGAnswer) → citation check → guards + judge LLM → repair ≤ 1 → quality check
  → answer + sources
```

| Layer | Technology |
| --- | --- |
| Web app | React 19, TypeScript, Vite |
| Backend | FastAPI, Pydantic, Uvicorn |
| Agent | LangGraph, LangChain |
| Retrieval | Chroma, BAAI/bge-m3, Arabic BM25 (`rank-bm25`), `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Models | OpenAI (writer and judge) or Groq (`openai/gpt-oss-120b`, the code default) |
| Speech | OpenAI or Groq speech-to-text; tiny-voca Arabic voice with CATT diacritics (local) |
| Memory | SQLite (`data/memory/memory.sqlite`) |

## Repository layout

| Path | Contents |
| --- | --- |
| `src/ingestion/` | PDF/JSON loading, chapter detection, chunking, book registry |
| `src/retrival/` | Embeddings, vector store, BM25, reranker, focused parent context |
| `src/agentic/` | LangGraph graph, nodes, prompts, schemas, retrieval tool, answer cache, token usage |
| `src/backend/` | FastAPI app, routes, security, chat, upload, reader, speech and memory services |
| `src/application/` | Book manager and RAG service used by the CLI and the agent |
| `agentic_eval/` | Book-neutral claim guards, entity and special-case retrieval |
| `frontend/` | React web app |
| `scripts/` | Evaluation and measurement scripts (judge comparison, retrieval, tokens, TTS trials) |
| `tests/` | Backend and agent test suites |
| `docs/` | Known limitations, phone access, measurement reports |
| `data/`, `indexes/`, `models/`, `cache/` | Books, search indexes, downloaded models, answer cache (all local, not in git) |

## Requirements

- Python 3.13 (the tested version)
- Node.js 20.19 or newer (Vite 7)
- An OpenAI API key and/or a Groq API key
- Enough RAM to load the embedding, reranker and voice models on CPU

## Setup

1. Create an environment and install the Python dependencies:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt -r requirements-backend.txt
   ```

2. Create your private settings file and add your keys:

   ```powershell
   Copy-Item .env.example .env
   ```

   Never commit `.env`. Keys are read only by the server.

3. Install the web app:

   ```powershell
   cd frontend
   npm install
   ```

4. Models:
   - `BAAI/bge-m3` and the cross-encoder download automatically into `models/` on first use.
   - The voice model is not downloaded automatically. Put the `tiny-voca-arabic-code-switching` folder in `models/` (or set `NATEQ_TTS_MODEL_DIR`). Without it, "listen to the answer" is unavailable; everything else works.

## Configuration

All settings are environment variables in `.env`; `.env.example` lists every option with comments. The main ones:

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY`, `GROQ_API_KEY` | Provider keys (server-side only) |
| `NATEQ_LLM_PROVIDER`, `NATEQ_LLM_MODEL` | Writer model (routing, rewriting, generation). Default: Groq |
| `NATEQ_JUDGE_PROVIDER`, `NATEQ_JUDGE_MODEL` | Separate judge model. Unset: the writer model judges |
| `NATEQ_ESCALATION_MODEL` | Optional stronger retry writer. Unset: off |
| `NATEQ_ANSWER_CACHE` | Accepted-answer cache. Default `cache/answers.sqlite`; `0` turns it off |
| `NATEQ_STT_PROVIDER`, `NATEQ_STT_MODEL` | Speech-to-text (default OpenAI `gpt-transcribe`) |
| `NATEQ_TTS_DIACRITIZER_MODEL`, `NATEQ_TTS_VOICE` | Diacritics model and voice for spoken answers |
| `NATEQ_BACKEND_*` | Backend limits and switches (uploads, speech, memory, serving the built web app) |

The configuration we measured and use:

```dotenv
NATEQ_LLM_PROVIDER=openai
NATEQ_LLM_MODEL=gpt-6.1-terra
NATEQ_JUDGE_PROVIDER=openai
NATEQ_JUDGE_MODEL=gpt-6-luna
```

## Books

Books are local and not in git (`data/books/`). Add one from the web app's upload page, or from the command line:

```powershell
python run.py --add-book "D:\Books\book.pdf" --book my_book --title "Book title"
python run.py --list-books
```

Only PDFs with a text layer are supported (no OCR). Page numbers in citations are PDF page numbers and can differ from the numbers printed in the book. The search index is built on the first question and reused afterwards.

## Running

**Development** (two terminals):

```powershell
# Terminal 1: backend on http://127.0.0.1:8000
python -B -m uvicorn src.backend.main:app --host 127.0.0.1 --port 8000 --workers 1

# Terminal 2: web app on http://127.0.0.1:5173 (proxies /api to port 8000)
cd frontend
npm run dev
```

**One port** (for phones and tablets through `tailscale serve`): build the web app with `npm run build`, set `NATEQ_BACKEND_SERVE_FRONTEND=true`, and run only the backend. See [docs/PHONE_ACCESS_AR.md](docs/PHONE_ACCESS_AR.md). Use `tailscale serve`, never `tailscale funnel`: funnel exposes NATEQ and your API keys' budget to the whole internet.

**Command line:**

```powershell
python run_agentic.py --list-books
python run_agentic.py --book my_book --question "سؤالك هنا"
```

## Tests

```powershell
# Backend and agent suites (fake models; no paid API calls)
python -m pytest

# Web app
cd frontend
npm run typecheck
npm run lint
npx playwright install   # first time only
npm test
```

The automated tests check code behaviour; they do not measure answer quality. Answer quality is measured separately with the scripts in `scripts/` (for example `judge_eval.py` and `compare_generation.py`), which call real models and cost money.

## Security

- API keys stay on the server, never in `VITE_` variables, the browser bundle, responses or logs.
- Every feature has its own rate limit; request bodies are validated strictly.
- Logs contain codes, sizes and timings, never question text or audio.
- Memory keys are 100 random bits; the server stores only their SHA-256 hash.

## Known limitations

About 22 seconds per text answer, no OCR, one worker and no user accounts, and small evaluation sets. Some guards were built from failures on one book. The full list is in [docs/KNOWN_LIMITATIONS_AR.md](docs/KNOWN_LIMITATIONS_AR.md).

## More documentation

- [AGENTIC_USAGE_AR.md](AGENTIC_USAGE_AR.md): using the agent
- [AGENTIC_API_CONTRACT.md](AGENTIC_API_CONTRACT.md): the agent's response contract
- [docs/PHONE_ACCESS_AR.md](docs/PHONE_ACCESS_AR.md): phone and tablet access
- [docs/KNOWN_LIMITATIONS_AR.md](docs/KNOWN_LIMITATIONS_AR.md): known limitations
