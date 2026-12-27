# HireLens

**See your resume through the job's eyes.**

HireLens is a Django web app that uses retrieval-augmented generation (RAG)
to compare a resume against a job description. Upload or paste both
documents and get an evidence-backed match report — then ask questions that
are answered from the retrieved passages, with citations.

It runs **fully locally with no API key**: documents are chunked, indexed
with TF-IDF vectors, and retrieved by cosine similarity. If you configure
an OpenAI-compatible provider, retrieved chunks are additionally passed to
that model to phrase answers.

## Features

- 📄 Upload a resume and job ad as **PDF/TXT/MD**, or paste the text
- 🎯 **Match score** blending skill coverage, semantic (TF-IDF) similarity,
  and keyword overlap
- ✅ Matched, missing, and bonus skills from a curated English/Persian
  skill taxonomy
- 🔎 **Evidence quotes** retrieved from the resume for each matched skill
- 🛠️ Concrete resume-improvement suggestions for every gap
- 🎤 Likely interview questions based on your matches and gaps
- 💬 **Ask the documents** — RAG question answering with cited sources
- 🌐 JSON API built with Django REST Framework
- 🐳 Docker / Docker Compose ready, responsive dark UI

## Quick start

```bash
git clone https://github.com/SetayeshMahdavi/hirelens.git
cd hirelens
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Open <http://127.0.0.1:8000> and click **Load sample data** to try it
instantly.

### Docker

```bash
docker compose up --build
```

Then open <http://127.0.0.1:8000>.

## Optional LLM answers

### Ollama (local)

```bash
ollama pull qwen2.5:7b
```

Then set these values in `.env`:

```bash
LLM_API_KEY=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen2.5:7b
```

### OpenAI-compatible provider

Copy `.env.example` to `.env` and set an OpenAI-compatible provider:

```bash
LLM_API_KEY=your-key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

Retrieval and scoring always stay local and deterministic; the model only
phrases answers from the retrieved chunks. Without a key, answers are
extractive and cite the same passages.

## API

```bash
# Create an analysis
curl -X POST http://127.0.0.1:8000/api/analyze/ \
  -H "Content-Type: application/json" \
  -d '{"title": "Backend role", "resume_text": "...", "job_text": "..."}'

# Ask a question about an analysis
curl -X POST http://127.0.0.1:8000/api/analysis/1/ask/ \
  -H "Content-Type: application/json" \
  -d '{"question": "Which required skills am I missing?"}'
```

## How it works

```
Resume + job ad
      │  extract text (PDF/TXT)
      ▼
Sentence-aware chunking (overlapping windows)
      │
      ▼
TF-IDF index ──► cosine retrieval ──► evidence quotes + Q&A citations
      │
      ├─► skill taxonomy matching (matched / missing / bonus)
      ├─► semantic similarity + keyword overlap
      ▼
Match score, suggestions, interview questions
```

| Layer | Choice |
|---|---|
| Backend | Django 5 + Django REST Framework |
| Retrieval | Local TF-IDF + cosine similarity (no external service) |
| Documents | pypdf for PDF extraction |
| Database | SQLite (swap via `DATABASE_PATH`; Postgres-ready settings) |
| Serving | Gunicorn + WhiteNoise, Docker Compose |

## Project structure

```
hirelens/
├── config/                 # Django settings, URLs, WSGI/ASGI
├── analysis/
│   ├── models.py           # Analysis model
│   ├── views.py            # Web views + DRF API
│   ├── services/
│   │   ├── rag.py          # Chunking, TF-IDF index, scoring, Q&A
│   │   └── documents.py    # PDF/TXT text extraction
│   ├── templates/          # Responsive UI
│   └── tests.py
├── Dockerfile
└── docker-compose.yml
```

## Tests

```bash
python manage.py test
```

## Roadmap

- Embedding-based retrieval (pgvector) alongside TF-IDF
- User accounts and saved application tracking
- Resume rewrite suggestions per bullet point
- Cover-letter generation from retrieved evidence

## Built with an AI agent

This project was built with the help of an AI agent.

## License

MIT — see [LICENSE](LICENSE).
