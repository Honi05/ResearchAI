# Eval data

| File | What it is |
|---|---|
| `corpus.jsonl` | Frozen arXiv corpus: 1686 unique papers, one JSON object per line, sorted by id |
| `golden.yaml` | 40 human-reviewed golden items covering 7 types (spec §9) |
| `thresholds.yaml` | CI retrieval gate, written by `radar eval set-threshold` from the baseline report |
| `prices.yaml` | Per-model token prices used for the cost table |

## Corpus: how it was fetched

`radar eval fetch-corpus` makes two queries, `cat:cs.AI` and `cat:cs.CL`. Each query:
- is restricted to `submittedDate` in **2024-06-01..2024-06-14**;
- is sorted by `submittedDate` descending;
- is capped at **1000 papers** (`PER_CATEGORY`).

Cross-listed papers are deduplicated and version suffixes are stripped.

**Both queries hit the 1000 cap.** The corpus therefore holds the newest 1000 papers of each category, not the full window:

| Query | Papers returned | First published | Last published |
|---|---|---|---|
| `cat:cs.CL` | 1000 | 2024-06-03T03:58:41Z | 2024-06-14T23:26:41Z |
| `cat:cs.AI` | 1000 | 2024-06-06T06:52:25Z | 2024-06-14T22:22:17Z |
| union (unique) | **1686** | 2024-06-03T03:58:41Z | 2024-06-14T23:26:41Z |

What this means for coverage:
- 1130 papers in the corpus carry cs.AI. The 130 published before 2024-06-06 are cross-listed cs.CL papers that came in through the cs.CL query.
- There are no cs.AI-only papers from before 2024-06-06T06:52Z.
- There is nothing from 2024-06-01 or 2024-06-02.

Treat the corpus as a fixed sample for evaluation, not as complete coverage of the window.

arXiv metadata is CC0 (public domain).

## Rebuild

```bash
uv run radar eval fetch-corpus   # rewrites eval/corpus.jsonl (network; ArxivClient waits at least 3 s between requests)
uv run radar eval build-db       # indexes it into data/eval.db (local only, gitignored)
uv run radar eval check-golden --min-per-type 5
```

The committed `corpus.jsonl` is the reference. A refetch can differ if arXiv's records change, for example through withdrawals or category edits, and any difference invalidates the baseline in `thresholds.yaml`.

## Golden set caveats

- **Filtered items are not filter-tested at retrieval level.** `radar eval run --retrieval-only` scores the raw question and ignores `expected_filters`. Category and date filters are only exercised in the full graph eval (`--variant graph`), where the `route` node must extract them (`plan_query` only rewrites the search query).
  - In g019, the June 4 paper SpecExec ranks highly but is excluded by `since: 2024-06-05`.
  - In g017, `since: 2024-06-09` excludes the June 6–8 preference-alignment papers.
- **Lookup items are not scored in the retrieval eval.** They are resolved by paper id.
- **Topic `expected_ids` may be incomplete.** They were judged from abstracts of the BM25 and FTS5 top candidates plus keyword greps, not from an exhaustive read of all 1686 papers.
