"""`radar eval ...` commands."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import typer
from rich.console import Console
from rich.markup import escape

from radar.config import Settings, get_settings
from radar.evals.corpus import (
    CORPUS_END,
    CORPUS_START,
    DEFAULT_CORPUS_PATH,
    DEFAULT_EVAL_DB_PATH,
    PER_CATEGORY,
    build_eval_db,
    fetch_corpus,
    read_corpus,
    write_corpus,
)
from radar.evals.golden import (
    GoldenError,
    GoldenItem,
    coverage_problems,
    dump_golden,
    load_golden,
    validate_against_corpus,
)
from radar.evals.pricing import DEFAULT_PRICES_PATH, estimate_cost, load_prices
from radar.evals.report import (
    CostRow,
    load_report,
    render_comparison,
    render_markdown,
    write_report,
)
from radar.evals.thresholds import (
    DEFAULT_THRESHOLDS_PATH,
    thresholds_from_report,
    write_thresholds,
)
from radar.kb.store import KnowledgeBase
from radar.models import Paper

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

# Heavy dependencies (langchain/langgraph/mcp) are imported lazily so that `import radar.cli`
# stays cheap; tests monkeypatch these two wrappers.


def open_runtime(*args: Any, **kwargs: Any) -> Any:
    from radar.graph.runtime import open_runtime as _open_runtime

    return _open_runtime(*args, **kwargs)


def get_chat_model(spec: str) -> BaseChatModel:
    from radar.llm.factory import get_chat_model as _get_chat_model

    return _get_chat_model(spec)


eval_app = typer.Typer(help="Evaluation harness: corpus, golden set, runs, reports.")
console = Console()

DEFAULT_GOLDEN_PATH = Path("eval/golden.yaml")
DEFAULT_REPORTS_DIR = Path("reports")

CorpusOpt = Annotated[Path, typer.Option("--corpus", help="Frozen corpus JSONL.")]
DbOpt = Annotated[Path, typer.Option("--db", help="Eval knowledge base path.")]
GoldenOpt = Annotated[Path, typer.Option("--golden", help="Golden set YAML.")]


def _fail(message: str, code: int = 1) -> typer.Exit:
    console.print(f"[red]error:[/red] {escape(message)}")
    return typer.Exit(code)


def _load_golden_or_exit(path: Path) -> list[GoldenItem]:
    if not path.exists():
        raise _fail(f"{path} not found (draft one with `radar eval draft-golden`)")
    try:
        return load_golden(path)
    except GoldenError as exc:
        raise _fail(str(exc)) from exc


def _papers_or_exit(db: Path) -> list[Paper]:
    if not db.exists():
        raise _fail(f"{db} not found; run `radar eval build-db` first")
    with KnowledgeBase(db) as kb:
        papers = list(kb.all_papers())
    if not papers:
        raise _fail(f"{db} is empty; run `radar eval build-db` first")
    return papers


@eval_app.command("build-db")
def build_db(corpus: CorpusOpt = DEFAULT_CORPUS_PATH, db: DbOpt = DEFAULT_EVAL_DB_PATH) -> None:
    """(Re)build the eval knowledge base from the frozen corpus."""
    if not corpus.exists():
        raise _fail(f"{corpus} not found (run `radar eval fetch-corpus`)")
    count = build_eval_db(corpus, db)
    console.print(f"indexed {count} papers into {db}")


@eval_app.command("fetch-corpus")
def fetch_corpus_cmd(
    out: Annotated[Path, typer.Option("--out")] = DEFAULT_CORPUS_PATH,
    start: Annotated[str, typer.Option("--start", help="YYYY-MM-DD")] = CORPUS_START.isoformat(),
    end: Annotated[str, typer.Option("--end", help="YYYY-MM-DD")] = CORPUS_END.isoformat(),
    per_category: Annotated[int, typer.Option("--per-category")] = PER_CATEGORY,
) -> None:
    """Fetch cs.AI + cs.CL papers for a fixed date window into the frozen corpus (network)."""

    from radar.ingest.arxiv_client import ArxivClient

    async def go() -> list[Paper]:
        async with ArxivClient() as client:
            return await fetch_corpus(
                client,
                start=date.fromisoformat(start),
                end=date.fromisoformat(end),
                per_category=per_category,
            )

    papers = asyncio.run(go())
    count = write_corpus(papers, out)
    console.print(f"wrote {count} papers to {out}")


@eval_app.command("draft-golden")
def draft_golden_cmd(
    n: Annotated[int, typer.Option("--n")] = 40,
    corpus: CorpusOpt = DEFAULT_CORPUS_PATH,
    out: Annotated[Path, typer.Option("--out")] = Path("eval/golden.draft.yaml"),
    seed: Annotated[int, typer.Option("--seed")] = 7,
    model: Annotated[str | None, typer.Option("--model", help="Defaults to RADAR_MODEL.")] = None,
) -> None:
    """Draft golden items with an LLM from sampled abstracts (review before use!)."""
    from radar.evals.drafting import DRAFT_HEADER, draft_golden

    spec = model or get_settings().model
    papers = read_corpus(corpus)
    items = asyncio.run(draft_golden(get_chat_model(spec), papers, n=n, seed=seed))
    dump_golden(items, out, header=DRAFT_HEADER)
    console.print(f"wrote {len(items)} draft items to {out}; review them into eval/golden.yaml")


@eval_app.command("check-golden")
def check_golden(
    golden: GoldenOpt = DEFAULT_GOLDEN_PATH,
    db: DbOpt = DEFAULT_EVAL_DB_PATH,
    show_hits: Annotated[bool, typer.Option("--show-hits")] = False,
    min_per_type: Annotated[int, typer.Option("--min-per-type")] = 3,
) -> None:
    """Validate the golden set against the eval corpus; optionally list search candidates
    (B = own BM25 top-10, F = FTS5 top-10, * = already in expected_ids)."""
    from contextlib import closing

    from radar.kb.fts_baseline import FTS5Baseline

    items = _load_golden_or_exit(golden)
    papers = _papers_or_exit(db)
    errors = validate_against_corpus(items, {p.id for p in papers})
    for problem in coverage_problems(items, min_per_type=min_per_type):
        console.print(f"[yellow]warning:[/yellow] {problem}")
    if show_hits:
        titles = {p.id: p.title for p in papers}
        with KnowledgeBase(db) as kb, closing(FTS5Baseline(papers)) as fts:
            for item in items:
                console.print(f"\n[bold]{item.id}[/bold] ({item.type}) {escape(item.question)}")
                bm25_ids = [h.id for h in kb.search(item.question, k=10)]
                fts_ids = fts.search(item.question, k=10)
                for pid in dict.fromkeys([*bm25_ids, *fts_ids]):
                    mark = "*" if pid in item.expected_ids else " "
                    src = ("B" if pid in bm25_ids else "-") + ("F" if pid in fts_ids else "-")
                    console.print(f"  {mark} {src} {pid}  {escape(titles[pid][:80])}")
    for error in errors:
        console.print(f"[red]{escape(error)}[/red]")
    if errors:
        raise typer.Exit(1)
    console.print(f"{len(items)} golden items OK")


def _retrieval_run(
    *, golden: Path, db: Path, reports_dir: Path, with_planner: bool, model_spec: str
) -> None:
    from radar.evals.runner import (
        build_retrieval_report,
        evaluate_retrieval,
        new_eval_id,
        plan_queries,
        retrieval_eval_results,
        retrieval_systems,
    )

    items = _load_golden_or_exit(golden)
    papers = _papers_or_exit(db)
    errors = validate_against_corpus(items, {p.id for p in papers})
    if errors:
        raise _fail("golden set does not match corpus:\n" + "\n".join(errors))
    planned: dict[str, str] | None = None
    if with_planner:
        from radar.evals.planner import graph_query_planner

        settings = get_settings().model_copy(update={"model": model_spec})
        planner = graph_query_planner(get_chat_model(model_spec), settings)
        planned = asyncio.run(plan_queries(items, planner))
    eval_id = new_eval_id()
    with (
        KnowledgeBase(db) as kb,
        retrieval_systems(kb, papers, planned=planned) as systems,
    ):
        outcome = evaluate_retrieval(items, systems)
        kb.record_eval_results(retrieval_eval_results(eval_id, outcome))
    report = build_retrieval_report(
        outcome,
        eval_id=eval_id,
        corpus_size=len(papers),
        golden_size=len(items),
        planner_model=model_spec if with_planner else None,
    )
    md_path, json_path = write_report(report, reports_dir)
    console.print(render_markdown(report).split("## By question type")[0], markup=False)
    console.print(f"report: {md_path} / {json_path}")


async def _full_run(
    *,
    settings: Settings,
    variant: Literal["graph", "react"],
    items: list[GoldenItem],
    papers: list[Paper],
    judge_spec: str | None,
    reports_dir: Path,
    prices_path: Path,
) -> Path:
    from radar.evals.judge import LLMJudge
    from radar.evals.runner import (
        build_full_report,
        full_eval_results,
        new_eval_id,
        run_full_eval,
    )

    eval_id = new_eval_id()
    judge = LLMJudge(get_chat_model(judge_spec), model_name=judge_spec) if judge_spec else None
    paper_map = {p.id: p for p in papers}

    def progress(outcome: object) -> None:
        qid = getattr(outcome, "question_id", "?")
        console.print(f"  done {qid}")

    async with open_runtime(settings, variant=variant) as runtime:
        outcomes = await run_full_eval(
            items,
            runtime,
            papers=paper_map,
            judge=judge,
            variant=variant,
            model_name=settings.model,
            eval_id=eval_id,
            on_item=progress,
        )
    prices = load_prices(prices_path)
    tokens_in = sum(o.run.tokens_in for o in outcomes)
    tokens_out = sum(o.run.tokens_out for o in outcomes)
    costs = [
        CostRow(
            role="answer",
            model=settings.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=estimate_cost(settings.model, tokens_in, tokens_out, prices),
        )
    ]
    if judge is not None and judge_spec is not None:
        costs.append(
            CostRow(
                role="judge",
                model=judge_spec,
                tokens_in=judge.metrics.tokens_in,
                tokens_out=judge.metrics.tokens_out,
                cost_usd=estimate_cost(
                    judge_spec, judge.metrics.tokens_in, judge.metrics.tokens_out, prices
                ),
            )
        )
    report = build_full_report(
        outcomes,
        eval_id=eval_id,
        variant=variant,
        model_name=settings.model,
        judge_model=judge_spec,
        corpus_size=len(papers),
        costs=costs,
    )
    with KnowledgeBase(settings.db_path) as kb:
        kb.record_eval_results(full_eval_results(eval_id, outcomes))
    md_path, _ = write_report(report, reports_dir)
    return md_path


@eval_app.command("run")
def run(
    variant: Annotated[str, typer.Option("--variant", help="graph | react")] = "graph",
    model: Annotated[str | None, typer.Option("--model", help="Defaults to RADAR_MODEL.")] = None,
    retrieval_only: Annotated[bool, typer.Option("--retrieval-only")] = False,
    with_planner: Annotated[
        bool, typer.Option("--with-planner", help="Retrieval-only: add plan_query rewrites (LLM).")
    ] = False,
    golden: GoldenOpt = DEFAULT_GOLDEN_PATH,
    db: DbOpt = DEFAULT_EVAL_DB_PATH,
    judge_model: Annotated[str | None, typer.Option("--judge-model")] = None,
    no_judge: Annotated[bool, typer.Option("--no-judge")] = False,
    limit: Annotated[int | None, typer.Option("--limit", min=1)] = None,
    reports_dir: Annotated[Path, typer.Option("--reports-dir")] = DEFAULT_REPORTS_DIR,
    prices: Annotated[Path, typer.Option("--prices")] = DEFAULT_PRICES_PATH,
) -> None:
    """Run the eval. --retrieval-only is deterministic and needs no LLM."""
    if variant not in ("graph", "react"):
        raise _fail("--variant must be graph or react", code=2)
    from radar.graph.react_baseline import ReactUnsupportedModelError
    from radar.mcp_client import RadarConnectionError

    base = get_settings()
    spec = model or base.model
    if retrieval_only:
        _retrieval_run(
            golden=golden,
            db=db,
            reports_dir=reports_dir,
            with_planner=with_planner,
            model_spec=spec,
        )
        return
    items = _load_golden_or_exit(golden)[:limit]
    papers = _papers_or_exit(db)
    errors = validate_against_corpus(items, {p.id for p in papers})
    if errors:
        raise _fail("golden set does not match corpus:\n" + "\n".join(errors))
    settings = base.model_copy(
        update={
            "model": spec,
            "db_path": db,
            "checkpoint_path": db.with_name(db.stem + "-checkpoints.db"),
        }
    )
    judge_spec = None if no_judge else (judge_model or base.judge_model)
    try:
        md_path = asyncio.run(
            _full_run(
                settings=settings,
                variant="graph" if variant == "graph" else "react",
                items=items,
                papers=papers,
                judge_spec=judge_spec,
                reports_dir=reports_dir,
                prices_path=prices,
            )
        )
    except ReactUnsupportedModelError as exc:
        raise _fail(str(exc), code=2) from exc
    except RadarConnectionError as exc:
        raise _fail(str(exc)) from exc
    console.print(f"report: {md_path}")


@eval_app.command("set-threshold")
def set_threshold(
    report: Annotated[Path, typer.Argument(help="Retrieval-only report (.json or .md).")],
    out: Annotated[Path, typer.Option("--out")] = DEFAULT_THRESHOLDS_PATH,
) -> None:
    """Write eval/thresholds.yaml from a retrieval-only baseline report."""
    try:
        data = thresholds_from_report(load_report(report))
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    write_thresholds(data, out)
    console.print(f"wrote {out}: {escape(str(data))}")


@eval_app.command("compare")
def compare(
    reports: Annotated[list[Path], typer.Argument(help="Report files (.json or .md).")],
    out: Annotated[Path | None, typer.Option("--out")] = None,
) -> None:
    """Comparison table across reports (markdown, for the README)."""
    try:
        loaded = [(path.stem, load_report(path)) for path in reports]
    except (OSError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    table = render_comparison(loaded)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table, encoding="utf-8")
    typer.echo(table)


@eval_app.command("langsmith")
def langsmith_cmd(
    variant: Annotated[str, typer.Option("--variant")] = "graph",
    model: Annotated[str | None, typer.Option("--model")] = None,
    golden: GoldenOpt = DEFAULT_GOLDEN_PATH,
    db: DbOpt = DEFAULT_EVAL_DB_PATH,
    dataset: Annotated[str, typer.Option("--dataset")] = "research-radar-golden",
    sync_only: Annotated[bool, typer.Option("--sync-only")] = False,
) -> None:
    """Optional: sync the golden set to a LangSmith dataset and run aevaluate() on it."""
    from radar.evals.langsmith_sync import run_langsmith_experiment, sync_golden_dataset
    from radar.mcp_client import RadarConnectionError

    items = _load_golden_or_exit(golden)
    added = sync_golden_dataset(items, dataset_name=dataset)
    console.print(f"dataset {dataset}: {added} examples added")
    if sync_only:
        return
    base = get_settings()
    settings = base.model_copy(update={"model": model or base.model, "db_path": db})
    chosen: Literal["graph", "react"] = "react" if variant == "react" else "graph"

    async def go() -> None:
        async with open_runtime(settings, variant=chosen) as runtime:
            await run_langsmith_experiment(
                runtime, dataset_name=dataset, experiment_prefix=f"radar-{chosen}"
            )

    try:
        asyncio.run(go())
    except RadarConnectionError as exc:
        raise _fail(str(exc)) from exc
    console.print("experiment submitted; see LangSmith")
