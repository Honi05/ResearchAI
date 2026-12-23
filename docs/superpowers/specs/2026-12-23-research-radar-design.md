# Research Radar — Design Spec

**Date:** 2026-12-23
**Status:** Draft for review
**Purpose:** CV/portfolio project demonstrating LangChain, LangGraph, MCP (own server), and solid Python engineering.

## 1. Goal & success criteria

Research Radar fetches recent arXiv papers, stores them in a self-built knowledge base (SQLite storage + own BM25 search engine), exposes that KB through a self-built MCP server, and answers user questions with a LangGraph workflow that talks to the KB **only via MCP**. Every run is traced and timed; an end-to-end evaluation harness measures retrieval quality, answer quality, and latency.

A reviewer succeeds if they can:
1. Clone the repo, run one command (`uv run radar ...` or `docker compose up`), and ask a question.
2. See the answer with valid arXiv citations, a per-node timing breakdown, and (optionally) a LangSmith trace.
3. Read a README with an architecture diagram, design decisions, and an eval results table.

Non-goals: full-text PDF ingestion, vector/semantic search, multi-user auth, production hosting.

## 2. Decisions (agreed)

| Topic | Decision |
|---|---|
| Data source | arXiv API (Atom), titles + abstracts + metadata |
| Storage | SQLite (WAL mode) |
| Search | Own tokenizer + own inverted index (persisted in SQLite tables) + own BM25 scoring. SQLite FTS5 used **only** as a reference baseline in tests/evals |
| MCP | Own server on official `mcp` Python SDK (FastMCP); stdio + streamable HTTP |
| Orchestration | Explicit LangGraph `StateGraph`; plus a `create_react_agent` baseline for comparison |
| LLM | Provider-agnostic factory: `claude-code` (custom adapter over Claude Code headless/Agent SDK, local personal use of subscription), `ollama`, `anthropic`, `openai` |
| Tracing | Own timing + run records in SQLite (always on) + optional LangSmith (env-var toggled) |
| Interfaces | Typer CLI + FastAPI/Jinja/HTMX web UI with SSE streaming |
| Tooling | uv, ruff, mypy --strict, pytest (+pytest-asyncio), pre-commit, GitHub Actions, Docker |

## 3. Architecture

```
arXiv API ──> ingest service ──> KnowledgeBase (SQLite + own BM25)
                                        ^
                                        |  (only via MCP)
                               radar-mcp server (FastMCP)
                                        ^
                                        |  langchain-mcp-adapters
CLI / Web UI ──> LangGraph workflow ────┘
                     │
                     └──> timing + run records (SQLite) ; LangSmith (optional)
```

Rule: the graph and the API never import `KnowledgeBase` directly for retrieval — they go through MCP tools. Ingest, MCP server, and evals use the `KnowledgeBase` interface; nothing outside `kb/` writes SQL.

## 4. Knowledge base (`radar.kb`)

### 4.1 Schema

```sql
papers(id TEXT PRIMARY KEY, title TEXT, abstract TEXT, authors JSON, categories JSON,
       published TEXT, updated TEXT, pdf_url TEXT, ingested_at TEXT)
terms(term TEXT PRIMARY KEY, df INTEGER)
postings(term TEXT, doc_id TEXT, tf INTEGER, PRIMARY KEY(term, doc_id))
doc_stats(doc_id TEXT PRIMARY KEY, length INTEGER)
kb_meta(key TEXT PRIMARY KEY, value TEXT)  -- doc_count, avg_doc_len, schema_version

runs(run_id TEXT PRIMARY KEY, thread_id TEXT, variant TEXT, question TEXT, answer TEXT,
     retrieved_ids JSON, citations JSON, model TEXT, created_at TEXT,
     total_ms REAL, llm_ms REAL, tool_ms REAL, tokens_in INTEGER, tokens_out INTEGER)
node_timings(run_id TEXT, node TEXT, started_at TEXT, duration_ms REAL)
eval_results(eval_id TEXT, run_id TEXT, question_id TEXT, metric TEXT, score REAL)
```

Migrations: numbered SQL files in `kb/migrations/`, applied by comparing `schema_version`.

### 4.2 Tokenizer
Unicode NFKC normalization, lowercase, split on non-alphanumerics while keeping hyphenated/numeric terms (`gpt-4`, `llama-3`), stopword removal, light suffix stemming (own implementation). Same tokenizer for indexing and queries. Thoroughly unit-tested.

### 4.3 Indexing (upsert)
Single transaction per batch: for each paper, delete old postings (adjust `df`), tokenize title (weight ×2) + abstract, insert postings, update `doc_stats`, then recompute `doc_count` and `avg_doc_len`. Re-ingesting the same id is idempotent.

### 4.4 Search
`search(query, k=5, *, categories=None, since=None) -> list[Hit]`: tokenize query → one SQL query fetching postings + doc lengths for query terms joined with `papers` for filters → BM25 in Python (`k1=1.5`, `b=0.75`, IDF = `ln(1 + (N - df + 0.5)/(df + 0.5))`) → top-k with scores and a snippet.

### 4.5 Interface
```python
class KnowledgeBase:
    def upsert_papers(self, papers: list[Paper]) -> UpsertResult
    def get(self, paper_id: str) -> Paper | None
    def search(self, query: str, k: int = 5, *, categories: list[str] | None = None,
               since: date | None = None) -> list[Hit]
    def stats(self) -> KBStats
    def record_run(self, run: RunRecord) -> None
    def list_runs(self, limit: int = 50) -> list[RunRecord]
```
Models are Pydantic (`radar.models`).

## 5. Ingestion (`radar.ingest`)
- `httpx` async client to `export.arxiv.org/api/query`, `feedparser` for Atom.
- Respects arXiv guidance: ≥3 s between requests; retries with exponential backoff on 5xx/timeouts.
- Pagination by `start`/`max_results`; query by category and date window.
- Maps entries → `Paper` → `kb.upsert_papers`. Returns `{fetched, inserted, updated}`.
- Tests use recorded Atom fixtures (no network).

## 6. MCP server (`radar.mcp_server`)

### Tools
| Tool | Inputs | Output |
|---|---|---|
| `search_papers` | `query: str`, `k: int = 5` (1–20), `categories: list[str] \| None`, `since: date \| None` | `list[{id, title, snippet, score, published}]` |
| `get_paper` | `paper_id: str` | `Paper` |
| `kb_stats` | — | `KBStats` (doc count, categories, date range, last ingest) |
| `ingest_arxiv` | `category \| query`, `max_results ≤ 200` | `{fetched, inserted, updated}` — registered only with `--allow-write` |

Returns Pydantic models → structured output.

### Resources & prompts
- `paper://{id}` — abstract as text. `kb://stats` — stats view.
- Prompt `research_brief(topic, days)`.

### Transports
- stdio (default): spawned by LangGraph; usable in Claude Code (`claude mcp add research-radar -- uv run radar mcp`) / Claude Desktop.
- Streamable HTTP: `radar mcp --http :8765` (used in docker-compose).

### Errors & safety
Input validation (k bounds, date parsing, known categories) → MCP tool errors with clear messages. Logging to stderr only. Write tool off by default.

## 7. LLM layer (`radar.llm`)
- `get_chat_model(settings) -> BaseChatModel` for `claude-code:*`, `ollama:*`, `anthropic:*`, `openai:*` (uses `init_chat_model` where possible).
- `ClaudeCodeChatModel(BaseChatModel)`: invokes Claude Code headless (`claude -p --output-format json`) or Claude Agent SDK; no native tool calling. Intended for the developer's local personal use; README notes subscription terms and that latency includes process overhead.
- `structured(model, schema)`: uses `with_structured_output` when supported, otherwise JSON-instruction prompt + Pydantic parse with one repair retry.

## 8. LangGraph workflow (`radar.graph`)

### State
```python
class RadarState(TypedDict):
    question: str
    intent: Literal["search", "lookup", "stats", "out_of_scope"]
    filters: Filters            # categories, since, paper_id
    query: str
    attempts: int
    hits: list[Hit]
    relevant_ids: list[str]
    answer: str
    citations: list[str]
    flagged_citations: list[str]
    timings: Annotated[list[NodeTiming], operator.add]
    tokens: Annotated[dict[str, int], merge_counts]
    messages: Annotated[list[AnyMessage], add_messages]  # conversation memory
```

### Nodes & edges
1. `route` — structured output → intent + filters. Edges: `out_of_scope→refuse`, `stats→fetch_stats`, `lookup→fetch_paper`, `search→plan_query`.
2. `plan_query` — question (+ conversation context) → BM25-friendly keyword query (acronym expansion, synonyms).
3. `retrieve` — MCP `search_papers(query, k, filters)`.
4. `grade_docs` — one batched structured LLM call → relevant ids.
5. Conditional: `len(relevant) ≥ 2 → generate`; elif `attempts < MAX_ATTEMPTS (2) → rewrite → retrieve`; else `generate` with insufficient-evidence instruction.
6. `generate` — structured `{answer, citations}` from graded abstracts only (or stats/paper for other intents).
7. `check_citations` — deterministic: drop + flag citations not in retrieved/fetched set.
8. `record_run` — persist run, node timings, tokens via KB (direct KB write is allowed here: it is tracing, not retrieval; implemented through a `RunRecorder` interface).
9. `refuse`, `fetch_stats` (MCP `kb_stats`), `fetch_paper` (MCP `get_paper`).

### Cross-cutting
- `@timed(name)` node decorator appends `NodeTiming`; MCP client wrapper separately accumulates tool time; LLM time from callbacks.
- Checkpointer: `AsyncSqliteSaver` (separate `checkpoints.db`), keyed by `thread_id`, enabling follow-ups.
- Streaming: `graph.astream(stream_mode=["updates", "messages"])` → CLI live progress and API SSE.
- LangSmith: enabled by `LANGSMITH_TRACING=true` + key; runs tagged with variant/model.

### ReAct baseline (`react_baseline.py`)
`create_react_agent` with the same MCP tools and a system prompt requiring citations. Same timing/recording. Only for tool-calling backends.

## 9. Evaluation (`radar.evals`)
- **Frozen corpus:** `eval/corpus.jsonl` (~2,000 cs.AI/cs.CL papers, fixed date window, committed; arXiv metadata is CC0). `radar eval build-db` builds `eval.db`.
- **Golden set:** `eval/golden.yaml`, ~40 items: `{id, question, type, expected_intent, expected_ids, key_points, expected_filters?, should_refuse?}`. Types: single-fact, topic, filtered, lookup, paraphrase, unanswerable, out-of-scope. Drafted via `radar eval draft-golden` (LLM from sampled abstracts), then human-reviewed.
- **Metrics:**
  - Retrieval (deterministic): recall@5, MRR, nDCG@5; comparisons: own BM25 vs FTS5; raw question vs `plan_query` output.
  - Routing accuracy.
  - Answers: citation validity, refusal correctness (deterministic); correctness vs key points and faithfulness vs cited abstracts (LLM judge, separately configured model, rubric published in report).
  - Ops: e2e p50/p95, per-node breakdown, LLM vs tool ms, tokens, estimated cost, retry rate.
- **Runner:** `radar eval run --variant graph|react --model <spec>` → `eval_results` + `reports/<ts>.md|json`. `radar eval compare` → comparison table for README. Optional LangSmith dataset sync + `langsmith.evaluate()`.
- **CI:** retrieval regression gate (recall@5 ≥ threshold set from first baseline) — no LLM. Full eval run manually.

## 10. Interfaces

### CLI (Typer, entry point `radar`)
`ingest`, `ask`, `chat`, `mcp [--http ADDR] [--allow-write]`, `serve`, `kb stats`, `eval build-db|draft-golden|run|compare`.

### Web UI (FastAPI + Jinja + HTMX + Chart.js, no JS build)
- **Ask:** chat with live node progress, streamed answer (SSE), citation cards linking to arXiv; thread id per session.
- **Runs:** recent runs table, per-node latency chart, p50/p95.
- **KB:** stats, "ingest now" (calls ingest service).
- API: `POST /api/ask` (SSE), `GET /api/runs`, `GET /api/kb/stats`, `POST /api/ingest`.

## 11. Configuration
`pydantic-settings` with `RADAR_` prefix: `RADAR_MODEL`, `RADAR_JUDGE_MODEL`, `RADAR_DB_PATH`, `RADAR_CHECKPOINT_PATH`, `RADAR_MCP_TRANSPORT` (`stdio|http`), `RADAR_MCP_URL`, `RADAR_MAX_ATTEMPTS`, `RADAR_TOP_K`. `.env.example` committed.

## 12. Error handling
- arXiv: retries/backoff; partial ingest reports counts and errors, never corrupts KB (transactions).
- MCP: validation errors returned as tool errors; graph `retrieve` node treats tool errors as zero hits and records them.
- LLM: structured-output parse failure → one repair retry → fallback (route defaults to `search`; grade treats all hits as relevant; generate returns error message) and recorded in run.
- API: SSE emits an `error` event; UI shows it.

## 13. Testing
- Unit: tokenizer, BM25 math (hand-computed cases), upsert/df bookkeeping, filters, metrics, citation checker, structured helper.
- Property-style check: own BM25 ranking vs FTS5 agreement on fixture corpus.
- Integration: MCP server via in-process client session on temp DB; graph with a fake chat model (scripted responses) covering each route, the rewrite loop, exhaustion, and citation flagging; API with httpx `AsyncClient`.
- No network in tests (recorded arXiv fixtures).

## 14. Project layout
```
pyproject.toml
src/radar/{config.py, models.py, cli.py}
src/radar/kb/{schema.sql, migrations/, tokenizer.py, bm25.py, store.py}
src/radar/ingest/{arxiv_client.py, service.py}
src/radar/mcp_server/server.py
src/radar/llm/{factory.py, claude_code.py, structured.py}
src/radar/graph/{state.py, nodes.py, build.py, react_baseline.py}
src/radar/tracing/{timing.py, mcp_timing.py}
src/radar/evals/{golden.py, metrics.py, judge.py, runner.py, report.py}
src/radar/api/app.py
src/radar/web/{templates/, static/}
eval/{corpus.jsonl, golden.yaml}
tests/{unit/, integration/, fixtures/}
Dockerfile, docker-compose.yml, .github/workflows/ci.yml, .env.example
README.md, docs/architecture.md
```

## 15. Milestones
1. KB: tokenizer, BM25, store, migrations, tests, FTS5 comparison.
2. arXiv ingest + CLI `ingest`, `kb stats`.
3. MCP server + tests + Claude Code demo.
4. LLM factory + claude-code adapter + LangGraph workflow + CLI `ask`/`chat`.
5. Tracing/timing + LangSmith.
6. Evals + ReAct baseline + reports.
7. FastAPI + web UI.
8. Docker, CI, README with diagrams and results.
