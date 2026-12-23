# Research Radar MCP server

`radar mcp` exposes the local arXiv knowledge base (SQLite + own BM25) as an MCP server built
on the official `mcp` Python SDK (FastMCP). The LangGraph workflow talks to the knowledge base
**only** through this server; you can also plug it into Claude Code, Claude Desktop or the MCP
Inspector.

## Run it

```bash
uv run radar mcp                        # stdio (default) — spawned by a client
uv run radar mcp --http :8765           # streamable HTTP on http://127.0.0.1:8765/mcp
uv run radar mcp --http 0.0.0.0:8765    # listen on all interfaces (used in docker-compose)
uv run radar mcp --allow-write          # also expose the ingest_arxiv write tool
```

The database comes from `RADAR_DB_PATH` (default `data/radar.db`); populate it first with
`uv run radar ingest ...`. Logs go to stderr (`RADAR_LOG_LEVEL`, default `INFO`) — stdout is
reserved for the MCP protocol.

`--http :PORT` binds to `127.0.0.1` with DNS-rebinding protection on. A non-loopback host such
as `0.0.0.0` disables that check (the `Host` header is the container/service name in docker);
only expose it on trusted networks — there is no authentication.

## Use from Claude Code

From the repository root:

```bash
claude mcp add research-radar -- uv run radar mcp
```

From anywhere (absolute paths; pick your own):

```bash
claude mcp add research-radar -e RADAR_DB_PATH=/abs/path/to/repo/data/radar.db -- uv run --directory /abs/path/to/repo radar mcp
```

Against a running HTTP server:

```bash
claude mcp add --transport http research-radar http://127.0.0.1:8765/mcp
```

Then ask Claude Code something like *"Use research-radar to find recent papers on retrieval
augmented generation and summarize them with citations"*, or run the `research_brief` prompt.

## Use from Claude Desktop

`claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "research-radar": {
      "command": "uv",
      "args": ["run", "--directory", "C:/path/to/repo", "radar", "mcp"],
      "env": { "RADAR_DB_PATH": "C:/path/to/repo/data/radar.db" }
    }
  }
}
```

## Inspect it

```bash
npx @modelcontextprotocol/inspector uv run radar mcp
```

## Tools

| Tool | Arguments | Result (`structuredContent`) |
|---|---|---|
| `search_papers` | `query: str`, `k: int = 5` (1–20), `categories: list[str] \| null` (e.g. `["cs.CL"]`), `since: "YYYY-MM-DD" \| null` | `{"result": [{"id", "title", "snippet", "score", "published"}, ...]}` best first; `[]` when nothing matches |
| `get_paper` | `paper_id: str` (`2401.01234`, `2401.01234v2`, `arXiv:2401.01234` and `cs/0101001` all accepted) | `Paper`: `id, title, abstract, authors, categories, published, updated, pdf_url, ingested_at` |
| `kb_stats` | — | `doc_count, avg_doc_len, categories{cat: count}, earliest_published, latest_published, last_ingest` |
| `ingest_arxiv` *(only with `--allow-write`)* | `category: str \| null`, `query: str \| null` (at least one), `max_results: int = 50` (1–200) | `fetched, inserted, updated, errors[]` |

Invalid input never crashes the server: the call returns an MCP tool error (`isError: true`)
whose text reads `Error executing tool <name>: <reason>`, e.g.
`Error executing tool search_papers: k must be between 1 and 20, got 50` or
`Error executing tool get_paper: Unknown paper id: 9999.99999`. Empty `since` / `categories`
mean "no filter".

## Resources and prompts

- `paper://{paper_id}` — markdown: title, id, date, categories, authors, abstract. Old-style ids
  containing `/` must be URL-encoded: `paper://cs%2F0101001`.
- `kb://stats` — the `kb_stats` result as JSON.
- Prompt `research_brief(topic, days=7)` — instructs the model to search the last `days` days,
  read the top abstracts with `get_paper`, and write a cited brief (citations as `[arXiv id]`).

## Python client

```python
from radar.config import get_settings
from radar.mcp_client import open_radar_tools

async with open_radar_tools(get_settings()) as (tools, lc_tools):
    hits = await tools.search_papers("retrieval augmented generation", k=5)
    print(tools.tool_ms)  # wall-clock ms spent in MCP calls (incl. LangChain tool calls)
```

`RADAR_MCP_TRANSPORT=stdio` (default) spawns `python -m radar mcp` per session;
`RADAR_MCP_TRANSPORT=http` + `RADAR_MCP_URL=http://host:8765/mcp` connects to a running server.
