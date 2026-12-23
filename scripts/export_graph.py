"""Print the Research Radar LangGraph as Mermaid; optionally update docs/README.

Usage:
    uv run python scripts/export_graph.py
    uv run python scripts/export_graph.py --out docs/graph.mmd --readme README.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from radar.graph.diagram import graph_mermaid

START = "<!-- GRAPH:START -->"
END = "<!-- GRAPH:END -->"


def replace_block(text: str, mermaid: str) -> str:
    """Replace everything between the GRAPH markers with a fenced mermaid block."""
    start = text.find(START)
    end = text.find(END)
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"markers {START} / {END} not found in README")
    block = f"{START}\n```mermaid\n{mermaid.strip()}\n```\n{END}"
    return text[:start] + block + text[end + len(END) :]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write the raw Mermaid to this file")
    parser.add_argument("--readme", type=Path, help="update the GRAPH block in this file")
    args = parser.parse_args()

    mermaid = graph_mermaid()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(mermaid.strip() + "\n", encoding="utf-8", newline="\n")
    if args.readme is not None:
        if not args.readme.exists():
            sys.stderr.write(f"note: {args.readme} does not exist yet; skipping README update\n")
        else:
            try:
                updated = replace_block(args.readme.read_text(encoding="utf-8"), mermaid)
            except ValueError as exc:
                sys.stderr.write(f"error: {exc}\n")
                return 1
            args.readme.write_text(updated, encoding="utf-8", newline="\n")
    sys.stdout.write(mermaid.strip() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
