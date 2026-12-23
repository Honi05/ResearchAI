# Research Radar: Architecture

This document goes deeper than the [README](../README.md). The design spec is in
[superpowers/specs/2026-12-23-research-radar-design.md](superpowers/specs/2026-12-23-research-radar-design.md).
The MCP tool reference is in [mcp.md](mcp.md).

## Components

| Package | Responsibility | Talks to |
|---|---|---|
| `radar.kb` | Owns the SQLite database: migrations, tokenizer, inverted index, BM25 search, snippets, run and eval records, JSONL loading. **The only package that executes SQL.** | SQLite |
| `radar.ingest` | arXiv Atom client (at least 3 s between requests, retries with exponential backoff on 5xx and timeouts, pagination) and `IngestService`, which maps entries to `Paper` and calls `upsert_papers` | arXiv API, `KnowledgeBase` |
| `radar.mcp_server` | FastMCP server `research-radar`: tools `search_papers`, `get_paper`, `kb_stats`, optional `ingest_arxiv`; resources `paper://{paper_id}`, `kb://stats`; prompt `research_brief`. Validates inputs, logs to stderr | `KnowledgeBase`, `IngestService` |
| `radar.mcp_client` | `RadarTools` protocol and `McpRadarTools` (typed wrapper over an MCP `ClientSession`, parses structured content, accumulates `tool_ms`), plus connection config for stdio and HTTP | MCP server |
| `radar.llm` | `get_chat_model("<provider>:<model>")`, the `claude-code` adapter, and `astructured()` (native structured output, or JSON instructions plus one repair retry) | LLM providers |
| `radar.graph` | `RadarState`, nodes, `build_graph()`, `Runtime` (`ask` and `stream`, which yield `GraphEvent`s), `RunRecorder`, the ReAct baseline, Mermaid export | `RadarTools`, LLM, `RunRecorder`, checkpointer |
| `radar.tracing` | `@timed` node decorator, `LLMTimingCallback` and `RunMetrics`, `ToolTimer`, LangSmith config | none |
| `radar.evals` | Golden set loading, metrics (recall@5, MRR, nDCG@5, routing, citations, refusals), LLM judge, runner, reports, thresholds | `KnowledgeBase`, `FTS5Baseline`, `Runtime` |
| `radar.api` and `radar.web` | FastAPI app: pages, `POST /api/ask` (SSE), `/api/runs`, `/api/kb/stats`, `POST /api/ingest`; Jinja and HTMX templates, no JS build | `Runtime`, `KnowledgeBase.list_runs`, MCP `kb_stats`, `IngestService` |
| `radar.cli` | Typer `radar` entry point | everything above |

**Boundary rules.** The graph and the API retrieve only through MCP (`RadarTools`). Run recording
is tracing, not retrieval, and goes through `RunRecorder` (`KBRunRecorder` in production,
`MemoryRunRecorder` in tests). The API's `/api/kb/stats` also goes through MCP `kb_stats`;
`/api/runs` reads `KnowledgeBase.list_runs`.

## Data model

One SQLite file (`RADAR_DB_PATH`, WAL mode, foreign keys on). Migrations are numbered SQL files in
`src/radar/kb/migrations/` (currently `0001_init.sql`), applied in order while the stored schema
version is lower than their number.

| Table | Purpose |
|---|---|
| `papers(id PK, title, abstract, authors JSON, categories JSON, published, updated, pdf_url, ingested_at)` | Paper metadata (versionless arXiv ids, UTC ISO-8601 timestamps) |
| `terms(term PK, df)` | Document frequency per term |
| `postings(term, doc_id, tf, PK(term, doc_id))` | Inverted index |
| `doc_stats(doc_id PK, length)` | Token length per document, for length normalisation |
| `kb_meta(key PK, value)` | `doc_count`, `avg_doc_len` (and the schema version) |
| `runs(run_id PK, thread_id, variant, question, answer, retrieved_ids JSON, citations JSON, flagged_citations JSON, intent, model, created_at, total_ms, llm_ms, tool_ms, tokens_in, tokens_out, error)` | One row per question answered (or failed) |
| `node_timings(run_id, node, started_at, duration_ms)` | Per-node timing rows for a run |
| `eval_results(eval_id, run_id, question_id, metric, score)` | Metric values per eval question |

`flagged_citations`, `intent` and `error` on `runs` are an intentional addition to the spec's
schema. They make citation problems, routing and fallbacks queryable for evals and the dashboard.

The LangGraph checkpointer uses a **separate** file (`RADAR_CHECKPOINT_PATH`) owned by
`AsyncSqliteSaver`, keyed by `thread_id`. Each turn's answer is stored as a message together with
the papers it cited, which is how follow-ups are resolved.

## Search: tokenizer and BM25

**Tokenizer** (`radar.kb.tokenizer.tokenize`), used identically for documents and queries:

1. Unicode NFKC normalisation, then lowercase.
2. Extract alphanumeric runs, optionally joined by single `-` or `.` characters.
3. A run that contains a digit is kept whole, so `gpt-4`, `llama-3`, `gpt-3.5` and `1.5` survive as
   single terms. Any other compound is split on `-` and `.` (`self-attention` becomes `self` and
   `attention`).
4. Drop stopwords (`STOPWORDS`, a fixed English list) and single letters.
5. Apply a light, rule-based suffix stemmer (`stem`; own implementation, it is not Porter). It
   handles plurals (`sses`, `ies`, `ches`/`shes`/`xes`/`zes`, trailing `s` except `ss`/`us`/`is`),
   `-ied`, `-ing`, `-ed` (undoubling a final consonant such as `runn` to `run`) and `-ly`. Tokens
   of three characters or fewer, and tokens containing digits, are never stemmed.

**Indexing** (`KnowledgeBase.upsert_papers`) runs in one transaction per batch. For each paper:
remove its old postings and decrement `df` (deleting terms whose `df` reaches 0), tokenize the title
twice (the title x2 weight is literal token duplication) plus the abstract, insert postings with
`tf`, increment `df`, and write `doc_stats.length` (so the duplicated title tokens count towards
length). After the batch, `doc_count` and `avg_doc_len` are recomputed. Re-upserting an id is
idempotent and is counted as `updated`.

**Scoring** (`radar.kb.bm25`), with N = `doc_count` and avgdl = `avg_doc_len`:

```text
idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(q, d) = sum over t in q of  idf(t) * tf(t,d) * (k1 + 1) / ( tf(t,d) + k1 * (1 - b + b * |d| / avgdl) )
k1 = 1.5,  b = 0.75
```

This IDF variant is never negative, so very common terms cannot subtract score. Query terms are
deduplicated (`sorted(set(tokenize(query)))`), so repeating a word in the query does not boost it.
Search semantics are OR: any matching term contributes. One SQL query fetches postings, `df` and
document lengths for the query terms, joined with `papers` for the `categories` and `since`
filters. Scoring and top-k happen in Python, ordered by score descending with the id as a
tie-breaker. Each `Hit` carries a snippet of about 240 characters from the abstract, starting a
few words before the first query match (`radar.kb.snippet`).

**Why not FTS5?** See the README design decisions. `FTS5Baseline` builds an in-memory FTS5 index
(`porter unicode61` tokenizer, title column weight 2.0) and serves as an oracle: tests check
ranking agreement on a fixture corpus, and evals report both engines' recall@5, MRR and nDCG@5.

## Life of a question

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant C as CLI / Web (SSE)
    participant R as Runtime
    participant G as LangGraph
    participant L as LLM
    participant M as MCP client (RadarTools)
    participant S as MCP server
    participant K as KnowledgeBase
    participant Rec as RunRecorder

    U->>C: question (+ thread_id)
    C->>R: stream(question, thread_id)
    R->>G: astream(state, config with thread_id, callbacks, tags)
    G->>L: route (structured: intent, filters)
    L-->>G: intent=search, filters
    G->>L: plan_query (query, resolved_question)
    L-->>G: keyword query
    loop up to RADAR_MAX_ATTEMPTS
        G->>M: search_papers(query, k, categories, since)
        M->>S: MCP tools/call
        S->>K: search(...)
        K-->>S: list of Hit
        S-->>M: structuredContent
        M-->>G: list of Hit (tool_ms grows)
        G->>L: grade_docs (one batched call)
        L-->>G: relevant_ids
        alt at least 2 relevant
            Note over G: leave the loop, go to generate
        else attempts left
            G->>L: rewrite query
        end
    end
    G->>M: get_paper for each relevant hit (full abstracts)
    G->>L: generate (answer, citations)
    L-->>G: answer (JSON, not streamed)
    G->>G: check_citations (drop and flag ids not retrieved)
    G->>Rec: record(RunRecord + node_timings)
    Rec->>K: record_run
    G-->>C: token event (checked answer, from record_run)
    G-->>R: final state
    R-->>C: GraphEvent final (run)
    C-->>U: answer, citation cards, per-node timings
```

Edges, as built in `radar.graph.build`: `route` branches on intent. `search` goes to `plan_query`,
then `retrieve`, `grade_docs`, and either `generate` (at least 2 relevant hits, or attempts used
up) or `rewrite` back to `retrieve`. `stats` goes to `fetch_stats` and `lookup` to `fetch_paper`,
both then to `generate`, which answers from the knowledge base statistics or the single paper.
`out_of_scope` goes to `refuse`. Every path ends `check_citations` (or `refuse`) then `record_run`.
Follow-ups reuse the `thread_id`, so the checkpointed messages (with their cited-paper lists) give
`route` and `plan_query` the conversation context. A `lookup` with no id falls back to an id in
the question, then to the previous turn's citations (the ordinal one, such as "the second paper",
otherwise the first).

## Tracing and timing model

| Measure | Source | Meaning |
|---|---|---|
| `node_timings[]` | `@timed(name)` around each node (a `NodeTiming` appended through a list-append reducer in the graph state) | Wall-clock time per node execution. A repeated node (for example `retrieve` after a rewrite) appears once per execution |
| `llm_ms`, `tokens_in`, `tokens_out` | `LLMTimingCallback` accumulating into `RunMetrics` | Sum of time spent inside chat-model calls (start to end callback of each call), and token usage from `usage_metadata` |
| `tool_ms` | `ToolTimer` shared by `McpRadarTools`; the run records the **delta** `tools.tool_ms - metrics.tool_ms_start` | Sum of MCP round-trip time (client to server to KB and back) during this run. Because the timer is shared across runs on one connection, the start value is captured when the run begins |
| `total_ms` | `RunMetrics.elapsed_ms()` | End-to-end wall clock for the run, from the start of `stream` to `record_run` |

Notes and invariants:

- `llm_ms` is a sum of per-call durations. Calls inside one node run sequentially, but the
  concurrent `get_paper` fetches in `generate` overlap, so `tool_ms` can exceed the wall-clock
  share of that node. Use node timings for the wall-clock breakdown.
- For the ReAct baseline, `tool_ms` is recorded through a LangChain tool interceptor
  (`ToolTimingInterceptor`) feeding the same `ToolTimer`, and nodes are reported as `agent` and
  `tools`.
- For `claude-code`, `llm_ms` includes CLI process start-up on every call.
- Every LLM call, including `generate`, is tagged `nostream`. The answer reaches the client once, as
  a `token` event carrying the citation-checked answer message that `record_run` writes, so flagged
  ids are never shown. Progress before that is streamed as per-node `node` events.
- With `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` set, the same runs are also traced to
  LangSmith, tagged with variant and model and with `thread_id` and `run_id` in the metadata (the
  radar run id becomes the root trace id when it is a UUID). The local SQLite records are always
  written, whether LangSmith is on or not.

## Error handling

| Where | Failure | Behaviour |
|---|---|---|
| Ingest | arXiv 5xx or timeout | Retries with exponential backoff. A partial ingest returns counts plus `errors`; pages already fetched are kept, and each batch is transactional so the KB is never left half-written |
| `kb load` | Missing file, invalid record | Exit 2 (missing file) or exit 1 (bad record, with `path:line`, or unreadable file). The whole file is validated before any write |
| MCP server | Bad input (`k` outside 1-20, bad `since` date, malformed category, `max_results` outside 1-200, unknown paper id) | MCP tool error (`isError`) with a clear message. The server never crashes on bad input |
| `retrieve` node | MCP tool error | Treated as zero hits; the error is recorded on the run. A dead server (connection failure) propagates instead |
| `fetch_stats`, `fetch_paper` | MCP tool error or unknown paper | `generate` returns a fixed "stats unavailable" or "paper not found" answer with no citations |
| LLM structured output | Parse failure after one repair retry | Per-node fallback: `route` defaults to intent `search` with no filters, `plan_query` uses the raw question, `grade_docs` keeps all hits, `rewrite` reuses the question, `generate` returns a generation-failed message. Each fallback is appended to `runs.error` |
| `generate` | `get_paper` fails for a hit | Falls back to the search snippet for that paper and records the error |
| Citations | Model cites an id it was not given | Dropped from `citations` and from the answer text, added to `flagged_citations` |
| Recording | Recorder raises | Logged and appended to the run's `error`; the answer is still returned |
| Runtime | Any exception inside a run | A failed run is recorded with its error and timings so it is visible in the dashboard |
| API | Any exception during `/api/ask` | Exactly one terminal SSE event ends the stream: `final` or `error`; the UI shows the error |

## Deployment topology

```mermaid
flowchart LR
    subgraph compose["docker compose (one image: research-radar:local)"]
        seed["seed<br/>radar kb load eval/corpus.jsonl<br/>(one-shot, idempotent)"]
        mcp["mcp<br/>radar mcp --http 0.0.0.0:8765"]
        web["web<br/>radar serve :8000<br/>RADAR_MCP_TRANSPORT=http"]
        ollama["ollama (profile: ollama)"]
        vol[("radar-data volume<br/>/data/radar.db, checkpoints.db")]
    end
    seed -->|writes| vol
    mcp -->|reads| vol
    web -->|records runs| vol
    web -->|"http://mcp:8765/mcp"| mcp
    web -->|"OLLAMA_HOST"| ollama
    host["host: browser 127.0.0.1:8000, Claude Code 127.0.0.1:8765"] --> web
    host --> mcp
```

- Startup order: `seed` must exit 0 before `mcp` starts, and `web` waits for `mcp` to be healthy.
- The host ports are published on `127.0.0.1` only (`RADAR_WEB_PORT`, `RADAR_MCP_PORT`). The MCP
  server has no authentication, and with a non-loopback bind inside the container its DNS-rebinding
  check is disabled, so do not publish it on a public interface.
- The image runs as the non-root user `radar` (uid 10001). `/data` is a named volume owned by that
  user.
- SQLite in WAL mode is shared by the three containers through the named volume. This works because
  they run on the same kernel. Do not replace it with a Windows bind mount.
- The default `docker compose up` seeds the data and serves the UI, but answering questions needs an
  LLM: Ollama (`--profile ollama`, or a host Ollama through
  `OLLAMA_HOST=http://host.docker.internal:11434`) or an API backend (`RADAR_MODEL=anthropic:...`
  plus `ANTHROPIC_API_KEY`). The `claude-code` backend is unavailable in containers.
- Locally without Docker, the default transport is stdio: the `Runtime` spawns `python -m radar mcp`
  as a subprocess with the same `RADAR_DB_PATH`.
