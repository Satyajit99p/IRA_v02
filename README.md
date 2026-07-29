# IRA v02 — Invoice Reconciliation Agent

Ground-up rebuild of the Invoice Reconciliation Agent. AI-powered reconciliation of
vendor invoices (Excel/CSV) against a system of record, with a LangGraph orchestration
engine, MCP tool server, RAG business-rules layer with citations, chat interface with
context summarisation + cold archival, and a domain-specific evaluation framework.

> Architecture and rationale: see `research/IRA_v01_codebase_inventory.md`
> (section "IRA v02 — Proposed Target Architecture") in the parent workspace.

## Status

**Scaffold only.** Package layout, configuration, and tooling are in place; implementation
lands phase by phase.

## Layout

```
src/ira/            installable package (src-layout)
  core/             settings, structured logging, retry, exceptions
  models/           pydantic domain + API models
  adapters/         external systems behind Protocols (db, vectorstore, storage, llm)
  agent/            LangGraph orchestrator, MCP tools, semantic router, tracing
  services/         business logic (ingestion, reconciliation, chat, context, documents, RAG)
  api/              FastAPI app factory + routes
evaluation/         metrics, RAGAS, batch runner, LLM judge, synthetic data ([eval] extra)
frontend/           React 18 + Vite + Tailwind
migrations/         SQL schema
scripts/            run_server, seed_db, smoke_test
tests/              unit / integration / e2e (+ fixtures)
```

## Running locally

```bash
# 1. One-time setup
python -m venv .venv && .venv\Scripts\activate        # Windows
pip install -e ".[dev]"
copy .env.example .env

# 2. Infrastructure
docker compose -f docker-compose.dev.yml up -d         # local Postgres
python scripts/seed_db.py                              # deterministic seed data

# 3. Backend  ->  http://localhost:8000  (Swagger at /docs)
python scripts/run_server.py

# 4. Frontend ->  http://localhost:5173
cd frontend && npm install && npm run dev

# 5. Smoke check (end-to-end sanity)
python scripts/smoke_test.py
```

Fully offline localhost run needs only Docker + [Ollama](https://ollama.com) —
local adapters replace Supabase (Postgres container), Chroma Cloud (on-disk Chroma),
and Azure Blob (local directory). Select via `.env`.

## Tests

```bash
pytest                 # unit + adapter-free integration (no services required)
pytest -m db           # + tests against the dockerised Postgres
pytest -m e2e          # + full-stack tests against a live localhost server + Ollama
```
