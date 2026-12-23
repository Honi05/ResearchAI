# Research Radar

**Ask questions about recent arXiv papers and get cited answers.** The pipeline is a self-built
BM25 search engine, a self-built MCP server and an explicit LangGraph workflow. Every run is
traced, timed and evaluated.

[![CI](https://github.com/Honi05/research-radar/actions/workflows/ci.yml/badge.svg)](https://github.com/Honi05/research-radar/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Features

- **Own search engine.** Unicode-aware tokenizer with light stemming, an inverted index stored in
  SQLite tables, and BM25 scoring (k1=1.5, b=0.75) written from scratch. SQLite FTS5 is used only
  as a reference baseline in tests and evals.
- **Own MCP server** (official `mcp` SDK, FastMCP). Tools `search_papers`, `get_paper`, `kb_stats`
  (plus `ingest_arxiv` behind `--allow-write`), resources `paper://{paper_id}` and `kb://stats`,
  and a `research_brief` prompt. Runs over stdio or streamable HTTP and plugs straight into
  Claude Code and Claude Desktop (see [docs/mcp.md](docs/mcp.md)).
- **Explicit LangGraph `StateGraph`.** Intent routing, query planning, retrieval, batched
  relevance grading, a bounded rewrite loop, structured answers and deterministic citation
  checking. Conversation memory comes from a SQLite checkpointer. A ReAct agent over the same
  tools is included as a baseline.
- **Provider-agnostic LLMs.** `claude-code`, `ollama`, `anthropic` and `openai` behind one
  `<provider>:<model>` spec.
- **Tracing and timing are always on.** Per-node timings, LLM vs MCP-tool milliseconds and token
  counts are stored for every run. LangSmith is optional.
- **Evaluation harness.** A frozen corpus and a 40-item golden set. It measures
  recall@5 / MRR / nDCG@5 (own BM25 vs FTS5), routing accuracy, citation validity, refusal
  correctness, LLM-judged correctness and faithfulness, and p50/p95 latency. CI runs a retrieval
  regression gate.
- **Two interfaces.** A Typer CLI, and a FastAPI + Jinja + HTMX web UI with SSE streaming and a
  runs dashboard.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (uv installs Python if needed).

```bash
git clone https://github.com/Honi05/research-radar.git
cd research-radar
uv sync

# Seed the knowledge base offline from the committed frozen corpus (1,686 cs.AI / cs.CL papers):
uv run radar kb load eval/corpus.jsonl
# ...or fetch fresh papers from arXiv:
uv run radar ingest --category cs.CL --max-results 200

uv run radar kb stats
uv run radar ask "What are recent approaches to evaluating LLM agents?"
uv run radar chat            # multi-turn; follow-ups share one checkpointed thread
uv run radar serve           # web UI on http://127.0.0.1:8000
```

The default model is `claude-code:sonnet`, which needs a logged-in Claude Code CLI on your own
machine (see [LLM backends](#llm-backends)). To use something else, set `RADAR_MODEL`, for
example `RADAR_MODEL=ollama:llama3.1`.

### Docker

```bash
docker compose up --build
# open http://127.0.0.1:8000
```

> **Read this before you run it.** The default `docker compose up` seeds the knowledge base and
> serves the UI, the KB page and the MCP server, **but it cannot answer questions on its own**.
> Answering needs an LLM: either start Ollama with `--profile ollama` (or point at an Ollama on
> your host), or set an API key (`RADAR_MODEL=anthropic:...` plus `ANTHROPIC_API_KEY`). The
> `claude-code` backend is for local, personal use through the Claude Code CLI on your own machine
> and is not available in containers.

`docker compose up` builds one image and runs three services:

| Service | What it does |
|---|---|
| `seed` | one-shot `radar kb load eval/corpus.jsonl` into the shared `/data/radar.db` volume (idempotent, no network) |
| `mcp` | `radar mcp --http 0.0.0.0:8765`, the MCP server |
| `web` | `radar serve` with `RADAR_MCP_TRANSPORT=http` and `RADAR_MCP_URL=http://mcp:8765/mcp` |

Both published ports are bound to `127.0.0.1` only (the MCP server has no authentication). Change
them with `RADAR_WEB_PORT` (default 8000) and `RADAR_MCP_PORT` (default 8765). Compose defaults
`RADAR_MODEL` to `ollama:llama3.1`. Pick one of:

```bash
# A) Ollama in a container. Pulls llama3.1 into a named volume on first run.
docker compose --profile ollama up --build

# B) Ollama already running on your host
OLLAMA_HOST=http://host.docker.internal:11434 docker compose up --build

# C) Anthropic API
RADAR_MODEL=anthropic:claude-sonnet-4-5 ANTHROPIC_API_KEY=sk-ant-... docker compose up --build
```

Data lives in the `radar-data` named volume. `docker compose down -v` resets it.

## Architecture

```mermaid
flowchart LR
    arxiv[("arXiv API")] -->|"httpx + feedparser, at least 3 s between requests"| ingest["Ingest service"]
    corpus[/"eval/corpus.jsonl"/] -->|"radar kb load"| kb
    ingest -->|"upsert_papers"| kb[("KnowledgeBase<br/>SQLite WAL + own BM25")]
    kb --- mcp["radar MCP server<br/>FastMCP: stdio / streamable HTTP"]
    lg["LangGraph StateGraph"] <-->|"MCP tools via langchain-mcp-adapters"| mcp
    cc["Claude Code / Claude Desktop"] <-->|"MCP"| mcp
    cli["Typer CLI"] --> lg
    web["FastAPI + HTMX web UI (SSE)"] --> lg
    lg <--> llm["LLM factory<br/>claude-code, ollama, anthropic, openai"]
    lg -->|"RunRecorder"| runs[("runs + node_timings")]
    lg -.->|"optional"| langsmith["LangSmith"]
```

**The rule that shapes the design:** the graph and the API never call the knowledge base for
retrieval directly. Everything goes through MCP tools, so the server that powers the app also
works with Claude Code unchanged. Only `radar.kb` executes SQL. Run recording goes through a
`RunRecorder` interface because it is tracing, not retrieval.

### The graph

Generated from the compiled graph by `scripts/export_graph.py`. A test fails if this diagram is
stale.

<!-- GRAPH:START -->
```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	route(route)
	plan_query(plan_query)
	retrieve(retrieve)
	grade_docs(grade_docs)
	rewrite(rewrite)
	generate(generate)
	check_citations(check_citations)
	record_run(record_run)
	refuse(refuse)
	fetch_stats(fetch_stats)
	fetch_paper(fetch_paper)
	__end__([<p>__end__</p>]):::last
	__start__ --> route;
	check_citations --> record_run;
	fetch_paper --> generate;
	fetch_stats --> generate;
	generate --> check_citations;
	grade_docs -.-> generate;
	grade_docs -.-> rewrite;
	plan_query --> retrieve;
	refuse --> record_run;
	retrieve --> grade_docs;
	rewrite --> retrieve;
	route -. &nbsp;lookup&nbsp; .-> fetch_paper;
	route -. &nbsp;stats&nbsp; .-> fetch_stats;
	route -. &nbsp;search&nbsp; .-> plan_query;
	route -. &nbsp;out_of_scope&nbsp; .-> refuse;
	record_run --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
<!-- GRAPH:END -->

- `route` classifies intent (`search`, `lookup`, `stats` or `out_of_scope`) and extracts filters.
- `plan_query` turns the question (plus conversation context) into a BM25-friendly keyword query
  and a standalone `resolved_question`.
- `retrieve` then `grade_docs`: one batched structured LLM call keeps only the relevant hits.
  With fewer than 2 relevant hits, `rewrite` reformulates the query and retrieves again, up to
  `RADAR_MAX_ATTEMPTS` retrieval attempts in total (default 2, so one rewrite). After that,
  `generate` answers with an insufficient-evidence note, or a fixed no-evidence answer if nothing
  was relevant.
- `check_citations` is deterministic. It drops and flags any citation that was not retrieved.
- `record_run` persists the answer, citations, per-node timings, LLM/tool milliseconds and tokens.

A deeper dive, including the data model, BM25 details, a sequence diagram and the timing model, is
in [docs/architecture.md](docs/architecture.md).

## Using with Claude Code

The MCP server is a normal stdio MCP server, so Claude Code can use your knowledge base directly:

```bash
# from the repo directory
claude mcp add research-radar -- uv run radar mcp

# from anywhere: pin the project and DB explicitly
claude mcp add research-radar -e RADAR_DB_PATH=/abs/path/to/research-radar/data/radar.db -- uv run --directory /abs/path/to/research-radar radar mcp

# or, with `docker compose up` running, over streamable HTTP
claude mcp add --transport http research-radar http://127.0.0.1:8765/mcp
```

Then ask Claude Code something like *"use research-radar to find recent papers on speculative
decoding"*. The write tool `ingest_arxiv` is registered only with `uv run radar mcp --allow-write`.
Claude Desktop config, the MCP Inspector command and the full tool reference are in
[docs/mcp.md](docs/mcp.md).

## Configuration

All settings use the `RADAR_` prefix and can live in `.env` (see [.env.example](.env.example)).

| Variable | Default | Meaning |
|---|---|---|
| `RADAR_MODEL` | `claude-code:sonnet` | LLM for the graph, as `<provider>:<model>` |
| `RADAR_JUDGE_MODEL` | `claude-code:sonnet` | LLM judge for evals (configured separately from `RADAR_MODEL`) |
| `RADAR_DB_PATH` | `data/radar.db` | Knowledge base, runs and eval results (SQLite) |
| `RADAR_CHECKPOINT_PATH` | `data/checkpoints.db` | LangGraph checkpointer (conversation threads) |
| `RADAR_MCP_TRANSPORT` | `stdio` | `stdio` spawns `radar mcp`; `http` connects to `RADAR_MCP_URL` |
| `RADAR_MCP_URL` | `http://127.0.0.1:8765/mcp` | MCP endpoint when the transport is `http` |
| `RADAR_MAX_ATTEMPTS` | `2` | Max retrieval attempts before answering with insufficient evidence (1-5) |
| `RADAR_TOP_K` | `5` | Hits retrieved per search (1-20) |
| `RADAR_LOG_LEVEL` | `INFO` | Log level (logs go to stderr) |

Other environment variables:

- `RADAR_CLAUDE_CLI`: path or name of the Claude Code CLI for the `claude-code` backend
  (default `claude` on `PATH`).
- `RADAR_WEB_PORT` and `RADAR_MCP_PORT`: host ports for `docker compose` (defaults 8000 and 8765,
  bound to `127.0.0.1`).
- `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OLLAMA_HOST`: credentials and endpoints for the matching
  providers.
- `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`: optional LangSmith tracing.

## LLM backends

| Spec | Backend | Tool calling (ReAct baseline) | Notes |
|---|---|---|---|
| `claude-code:<model>` | Local Claude Code CLI (`claude -p`, headless) | no | Uses your logged-in Claude Code. Local personal use only. Not available in containers. |
| `ollama:<model>` | Ollama (`OLLAMA_HOST`) | model-dependent | Default in Docker (`ollama:llama3.1`) |
| `anthropic:<model>` | Anthropic API | yes | Needs `ANTHROPIC_API_KEY` |
| `openai:<model>` | OpenAI API | yes | Needs `OPENAI_API_KEY` |

**About `claude-code`.** The adapter (`radar.llm.claude_code.ClaudeCodeChatModel`) runs the Claude
Code CLI in headless mode, so usage counts against your own Claude subscription. It exists for the
developer's own local experimentation. Do not use it to serve other people or inside a deployed
service, and check Anthropic's current terms for your plan before relying on it. Every LLM call
starts a CLI process, so latency includes process start-up overhead on top of model time. In the
full eval run a question took 55 s at p50 and 121 s at p95 (see [Evaluation](#evaluation)). Compare against an API backend before drawing latency conclusions. The CLI has no native tool calling, so structured
outputs use a JSON-instruction plus Pydantic-parse fallback with one repair retry, and the ReAct
baseline needs a tool-calling backend.

## Design decisions

- **Own tokenizer, inverted index and BM25 instead of FTS5.** The point of the project is to show
  search internals: tokenizer, df/tf bookkeeping on upsert, and BM25 math with hand-computed unit
  tests. FTS5 stays as an oracle. A property-style test checks ranking agreement on a fixture
  corpus, and the evals report both engines side by side. On the real golden set the two are close
  to parity: identical recall@5 (0.833), MRR 0.850 vs 0.860, nDCG@5 0.811 vs 0.824 (see
  [Evaluation](#evaluation)). The small gap is plausible given different stemmers (own light
  stemmer vs FTS5's `porter`) and different title weighting (the title is indexed twice vs an FTS5
  column weight of 2.0).
- **MCP as the only retrieval boundary.** The LangGraph workflow sees only MCP tools. That forces a
  typed tool contract (Pydantic structured output), makes the KB reusable from Claude Code
  unchanged, and allows the Docker split into separate `mcp` and `web` processes. The cost is a
  small per-call overhead, measured separately as `tool_ms`.
- **Explicit `StateGraph` over a ReAct loop.** Routing, grading, a bounded rewrite loop and
  deterministic citation checking are explicit nodes. Behaviour is inspectable, testable with a
  scripted fake chat model, and bounded in cost. A ReAct baseline (`--variant react`, built on
  `langchain.agents.create_agent`, the replacement for the deprecated `create_react_agent`) uses
  the same MCP tools, so the trade-off can be measured rather than asserted. That comparison has
  not been run yet (see [Evaluation](#evaluation)).
- **Structured output with a JSON fallback.** Backends with native structured output use it. For
  backends without it (`claude-code`), the schema is injected into the system prompt, the reply is
  parsed and validated with Pydantic, and a failed parse gets one repair retry. If that also
  fails, each node has a defined fallback (for example `route` defaults to `search` and
  `grade_docs` keeps all hits) and the failure is recorded in `runs.error`.
- **Deterministic citation check.** An LLM is never trusted to police its own citations. Any id
  that was not retrieved in this run is dropped from the citations, removed from the answer text
  and listed in `flagged_citations`.
- **Follow-ups via cited-paper memory.** The checkpointer stores each turn's answer along with the
  papers it cited. `route` and `plan_query` see the recent turns and the "Cited:" list, so "tell me
  more about the second paper" becomes a lookup of the right id. `plan_query` also emits a
  `resolved_question` (the standalone form), which grading, rewriting and generation use.
- **Prompt-injection delimiters.** Paper titles and abstracts are untrusted text. They are wrapped
  in `<paper id="...">` blocks, any `<paper` / `</paper` inside the text is neutralised so it cannot
  close the block, and the system prompts state that content inside those tags is data, never
  instructions.
- **Schema deviation from the spec (intentional).** The `runs` table has three extra columns:
  `flagged_citations`, `intent` and `error`. Flagged citations and fallback errors are first-class
  eval signals, and the runs dashboard needs the intent without re-parsing answers.
- **SQLite everywhere.** One file in WAL mode for the KB and runs. The checkpointer uses a separate
  `checkpoints.db` owned by LangGraph, so radar migrations never touch it.
- **Offline seeding.** `radar kb load eval/corpus.jsonl` makes the demo, larger test fixtures and
  the Docker stack independent of arXiv availability and its rate limits.
- **Windows notes.** Developed on Windows. The `claude-code` adapter resolves `claude.cmd` through
  `PATHEXT`, kills the whole process tree on timeout (`taskkill /T`), falls back to running the
  subprocess in a worker thread when the event loop has no subprocess support (Windows selector
  loop), and guards against
  `cmd.exe` mangling special characters in arguments. `radar serve` runs uvicorn without reload or
  workers to avoid the Proactor/selector event-loop problem. In Docker, use the named volume rather
  than a Windows bind mount for the shared SQLite file.

## Evaluation

The harness (`radar.evals`) runs a golden set of 40 hand-reviewed questions (`eval/golden.yaml`):
8 single-fact, 6 topic, 6 filtered, 5 lookup, 5 paraphrase, 5 unanswerable and 5 out-of-scope.
It runs them against a frozen corpus (`eval/corpus.jsonl`, arXiv metadata, CC0).

**Corpus coverage, stated honestly.** The corpus holds 1,686 unique papers from 2024-06-01..14
fetched via two queries (`cat:cs.AI`, `cat:cs.CL`). **Both queries hit their 1,000-paper cap**, so
the corpus is the newest 1,000 papers of each category, not the full window: nothing before
2024-06-03, and no cs.AI-only papers before 2024-06-06. It is a fixed sample for evaluation, not
complete coverage. Details are in [eval/README.md](eval/README.md).

What is measured:

- **Retrieval (deterministic, no LLM):** recall@5, MRR, nDCG@5 for own BM25 vs FTS5 on the raw
  question, optionally with `plan_query` rewrites. Only the 25 single-fact, topic, filtered and
  paraphrase items are retrieval-scored. Lookup items resolve by id, and unanswerable and
  out-of-scope items have no expected papers.
- **Routing accuracy.**
- **Answers:** citation validity and refusal correctness (deterministic); correctness vs key
  points and faithfulness vs cited abstracts (LLM judge with a separately configured model).
- **Ops:** end-to-end p50/p95, per-node breakdown, LLM vs tool milliseconds, tokens, estimated
  cost.

```bash
uv run radar eval build-db                                   # index the frozen corpus into data/eval.db
uv run radar eval run --retrieval-only                       # deterministic, no LLM
uv run radar eval run --retrieval-only --with-planner        # adds bm25+plan_query (needs an LLM)
uv run radar eval run --variant graph --model ollama:llama3.1
uv run radar eval run --variant react --model anthropic:claude-sonnet-4-5
uv run radar eval compare reports/<a>.md reports/<b>.md
```

Reports are written to `reports/<timestamp>.md` (the Markdown summaries are committed; raw JSON
is gitignored). CI runs only the retrieval regression gate: own BM25 recall@5 on the frozen corpus
must stay at or above the floor in `eval/thresholds.yaml` (currently 0.78, which is the baseline
minus 0.05, rounded down). No LLM is involved. Full evals are run manually.

### Results

<!-- EVAL-RESULTS:START -->
Retrieval-only baseline, 2026-12-23, 1,686-paper corpus, 40 golden items (25 retrieval-scored),
no LLM (`reports/20261223T201230Z.md`), plus one run adding the `plan_query` rewrite with
`claude-code:sonnet` (`reports/20261223T201426Z.md`, a **single LLM run**, so treat the
`plan_query` row as indicative, not as a stable estimate):

| Retriever | Query | recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| own BM25 | raw question | 0.833 | 0.850 | 0.811 |
| SQLite FTS5 | raw question | 0.833 | 0.860 | 0.824 |
| own BM25 | `plan_query` rewrite (single LLM run) | 0.980 | 0.940 | 0.926 |

By question type for own BM25 on the raw question: single-fact and filtered items are essentially
solved (recall@5 1.000), topic items reach 0.806, and **paraphrase items are the weak spot at
0.400 recall@5** (the keyword-only BM25 does not bridge vocabulary gaps). The `plan_query` rewrite
is what lifts the paraphrase items.

| Type | recall@5 | MRR | nDCG@5 |
|---|---|---|---|
| single-fact | 1.000 | 1.000 | 1.000 |
| topic | 0.806 | 1.000 | 0.822 |
| filtered | 1.000 | 1.000 | 0.987 |
| paraphrase | 0.400 | 0.250 | 0.286 |

Sources: [reports/20261223T201230Z.md](reports/20261223T201230Z.md),
[reports/20261223T201426Z.md](reports/20261223T201426Z.md).
<!-- EVAL-RESULTS:END -->

**End-to-end answer quality and latency.**

<!-- EVAL-FULL:START -->
Full end-to-end run of the explicit graph (`--variant graph`) on 2026-12-23: all 40 golden items,
answering with `claude-code:haiku` and judged by `claude-code:haiku`, over the 1,686-paper corpus.
This ran on the `claude-code` backend (a local subscription, so the cost table shows $0 because no
price is configured for it). Report: [reports/20261223T210826Z.md](reports/20261223T210826Z.md).
**Caveat:** the judge is the same model family as the answerer, which can inflate correctness and
faithfulness scores (self-preference bias), and 40 items is a small sample. Treat the numbers as
indicative, not as a benchmark.

| recall@5 | MRR | nDCG@5 | routing | citation validity | refusal correctness | correctness | faithfulness |
|---|---|---|---|---|---|---|---|
| 0.940 | 0.890 | 0.890 | 0.950 | 1.000 | 0.975 | 0.758 | 0.933 |

| Type (items) | recall@5 | routing | refusal correctness | correctness | faithfulness |
|---|---|---|---|---|---|
| single-fact (8) | 1.000 | 1.000 | 1.000 | 0.938 | 1.000 |
| topic (6) | 0.917 | 1.000 | 1.000 | 0.667 | 0.917 |
| filtered (6) | 1.000 | 1.000 | 1.000 | 0.708 | 0.917 |
| lookup (5) | n/a | 1.000 | 1.000 | 0.900 | 1.000 |
| paraphrase (5) | 0.800 | 1.000 | 0.800 | 0.500 | 0.800 |
| unanswerable (5) | n/a | 0.600 | 1.000 | n/a | n/a |
| out-of-scope (5) | n/a | 1.000 | 1.000 | n/a | n/a |

| Latency (40 runs) | p50 | p95 | mean LLM time per run | mean MCP tool time per run | retry rate | error rate |
|---|---|---|---|---|---|---|
| end to end | 55.2 s | 120.7 s | 56.7 s | 121 ms | 55% | 0% |

What this shows:

- **Retrieval inside the graph beats raw BM25.** recall@5 is 0.940 in the graph vs 0.833 for raw
  BM25 on the same corpus, because `plan_query` and the rewrite loop repair weak queries. The
  retry rate says why: 55% of runs needed a second retrieval attempt.
- **Paraphrase is the weakest type** on every measure (correctness 0.500, recall@5 0.800), which
  fits the earlier retrieval-only result: a keyword engine struggles with vocabulary gaps.
- **Unanswerable routing is 0.6, but refusal correctness is 1.000.** Two unanswerable questions were
  routed to `search` rather than flagged up front, yet the system still declined to answer them.
- **Citations were never invalid** (1.000): the deterministic check plus grounding in retrieved
  papers holds up. Correctness (0.758) is the lowest answer metric, with topic and filtered
  questions the main losses.
- **Latency is dominated by the LLM calls**, not retrieval: MCP tool time averages 121 ms per run
  against 56.7 s of LLM time. On `claude-code` every call also pays Claude Code CLI process
  overhead, so these latencies are not representative of an API backend.
<!-- EVAL-FULL:END -->

| Variant | Status |
|---|---|
| ReAct baseline (`--variant react`) | not run: needs a tool-calling backend (anthropic, openai or ollama); the `claude-code` adapter has no tool calling |

## Testing

```bash
uv run pytest                     # unit + integration; no network, no real LLM
uv run pytest -m network          # live arXiv tests (opt-in)
uv run pytest -m llm              # tests that call a real model (opt-in)
uv run pytest tests/integration/test_retrieval_gate.py -v   # retrieval regression gate
uv run ruff check . && uv run ruff format --check . && uv run mypy --strict src
uv run pre-commit install         # run the same checks on every commit
```

The tests cover tokenizer and BM25 math with hand-computed cases, upsert and df bookkeeping, own
BM25 vs FTS5 agreement, the MCP server through in-process and transport-level clients, every
graph route (including the rewrite loop, exhaustion and citation flagging) with a scripted fake
chat model, and the API through `httpx.AsyncClient`. arXiv responses are recorded fixtures. Doc
drift tests check that every `uv run radar ...` command in this README exists, every setting is
documented here and in `.env.example`, and the graph diagram matches the compiled graph. CI runs
lint and types, the test suite on Python 3.12 and 3.13, the retrieval gate, and a Docker build plus
compose smoke test.

## Project layout

```text
src/radar/
  config.py  models.py  cli.py  cli_ask.py  mcp_client.py
  kb/            tokenizer.py  bm25.py  snippet.py  store.py  fts_baseline.py  jsonl.py  migrate.py  migrations/
  ingest/        arxiv_client.py  service.py
  mcp_server/    server.py  validation.py  errors.py
  llm/           factory.py  claude_code.py  structured.py
  graph/         state.py  nodes.py  prompts.py  build.py  runtime.py  events.py  recorder.py  citations.py  react_baseline.py  diagram.py
  tracing/       timing.py  mcp_timing.py  langsmith.py
  evals/         golden.py  metrics.py  judge.py  runner.py  report.py  corpus.py  thresholds.py  ...
  api/           app.py  routes_*.py  sse.py
  web/           templates/  static/
eval/            corpus.jsonl  golden.yaml  thresholds.yaml  prices.yaml  README.md
tests/           unit/  integration/  fixtures/
scripts/         export_graph.py
docs/            architecture.md  mcp.md  graph.mmd
Dockerfile  docker-compose.yml  .github/workflows/ci.yml  .env.example
```

## License

[MIT](LICENSE). arXiv metadata in `eval/corpus.jsonl` is CC0.
