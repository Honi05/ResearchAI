from collections.abc import Callable

from radar.kb.fts_baseline import FTS5Baseline
from radar.models import Paper

PaperFactory = Callable[..., Paper]


def test_title_match_outranks_abstract_match(make_paper: PaperFactory) -> None:
    fts = FTS5Baseline(
        [
            make_paper(id="abs", title="unrelated words", abstract="diffusion appears here once"),
            make_paper(id="tit", title="diffusion", abstract="unrelated words appear here"),
        ]
    )
    assert fts.search("diffusion") == ["tit", "abs"]
    fts.close()


def test_or_semantics_and_k(make_paper: PaperFactory) -> None:
    fts = FTS5Baseline(
        [
            make_paper(id="a", title="graph networks", abstract="x"),
            make_paper(id="b", title="speech", abstract="y"),
            make_paper(id="c", title="nothing", abstract="z"),
        ]
    )
    assert set(fts.search("graph speech", k=5)) == {"a", "b"}
    assert len(fts.search("graph speech", k=1)) == 1
    fts.close()


def test_degenerate_queries_return_empty(make_paper: PaperFactory) -> None:
    fts = FTS5Baseline([make_paper(id="a", title="graph", abstract="x")])
    assert fts.search("") == []
    assert fts.search("the of") == []
    assert fts.search('"*^()') == []
    assert fts.search("graph", k=0) == []
    fts.close()
