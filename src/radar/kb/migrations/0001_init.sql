-- 0001_init: papers, inverted index, KB metadata, run tracing, eval results.
-- Deviation from spec section 4.1 (intentional): runs has extra flagged_citations, intent, error.

CREATE TABLE IF NOT EXISTS kb_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS papers (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    abstract    TEXT NOT NULL,
    authors     TEXT NOT NULL DEFAULT '[]',   -- JSON array of strings
    categories  TEXT NOT NULL DEFAULT '[]',   -- JSON array of strings
    published   TEXT NOT NULL,                -- ISO-8601 UTC
    updated     TEXT NOT NULL,                -- ISO-8601 UTC
    pdf_url     TEXT,
    ingested_at TEXT NOT NULL                 -- ISO-8601 UTC
);
CREATE INDEX IF NOT EXISTS idx_papers_published ON papers(published);

CREATE TABLE IF NOT EXISTS terms (
    term TEXT PRIMARY KEY,
    df   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS postings (
    term   TEXT NOT NULL,
    doc_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    tf     INTEGER NOT NULL,
    PRIMARY KEY (term, doc_id)
);
CREATE INDEX IF NOT EXISTS idx_postings_doc ON postings(doc_id);

CREATE TABLE IF NOT EXISTS doc_stats (
    doc_id TEXT PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    length INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id            TEXT PRIMARY KEY,
    thread_id         TEXT NOT NULL,
    variant           TEXT NOT NULL,
    question          TEXT NOT NULL,
    answer            TEXT NOT NULL,
    retrieved_ids     TEXT NOT NULL DEFAULT '[]',   -- JSON
    citations         TEXT NOT NULL DEFAULT '[]',   -- JSON
    flagged_citations TEXT NOT NULL DEFAULT '[]',   -- JSON (deviation)
    intent            TEXT,                         -- deviation
    model             TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    total_ms          REAL NOT NULL,
    llm_ms            REAL NOT NULL DEFAULT 0,
    tool_ms           REAL NOT NULL DEFAULT 0,
    tokens_in         INTEGER NOT NULL DEFAULT 0,
    tokens_out        INTEGER NOT NULL DEFAULT 0,
    error             TEXT                          -- deviation
);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);

CREATE TABLE IF NOT EXISTS node_timings (
    run_id      TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    node        TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    duration_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_node_timings_run ON node_timings(run_id);

CREATE TABLE IF NOT EXISTS eval_results (
    eval_id     TEXT NOT NULL,
    run_id      TEXT NOT NULL,
    question_id TEXT NOT NULL,
    metric      TEXT NOT NULL,
    score       REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_results_eval ON eval_results(eval_id);
