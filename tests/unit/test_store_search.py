from collections.abc import Callable
from datetime import UTC, date, datetime

import pytest

from radar.kb.store import KnowledgeBase
from radar.models import Paper

PaperFactory = Callable[..., Paper]


@pytest.fixture
def greek_kb(tmp_kb: KnowledgeBase, make_paper: PaperFactory) -> KnowledgeBase:
    # Token streams (title counted twice):
    #   d1: alpha alpha beta                 len 3
    #   d2: gamma gamma alpha beta beta      len 5
    #   d3: delta delta epsilon              len 3
    # N = 3, avgdl = 11/3; df(alpha) = df(beta) = 2 -> idf = ln(1 + 1.5/2.5) = ln 1.6 = 0.470004
    tmp_kb.upsert_papers(
        [
            make_paper(id="d1", title="alpha", abstract="beta"),
            make_paper(id="d2", title="gamma", abstract="alpha beta beta"),
            make_paper(id="d3", title="delta", abstract="epsilon"),
        ]
    )
    return tmp_kb


class TestScoring:
    def test_single_term_hand_computed(self, greek_kb: KnowledgeBase) -> None:
        hits = greek_kb.search("alpha")
        # d1: tf=2, dl=3 -> 0.470004 * 5 / (2 + 1.5*(0.25 + 0.75*3/(11/3))) = 0.713109
        # d2: tf=1, dl=5 -> 0.470004 * 2.5 / (1 + 1.5*(0.25 + 0.75*5/(11/3))) = 0.403909
        assert [h.id for h in hits] == ["d1", "d2"]
        assert hits[0].score == pytest.approx(0.713109, abs=1e-5)
        assert hits[1].score == pytest.approx(0.403909, abs=1e-5)

    def test_multi_term_scores_add_up(self, greek_kb: KnowledgeBase) -> None:
        hits = greek_kb.search("alpha beta")
        # d1: 0.713109 + beta(tf=1, dl=3) 0.511885 = 1.224994
        # d2: 0.403909 + beta(tf=2, dl=5) 0.601168 = 1.005077
        assert [h.id for h in hits] == ["d1", "d2"]
        assert hits[0].score == pytest.approx(1.224994, abs=1e-5)
        assert hits[1].score == pytest.approx(1.005077, abs=1e-5)

    def test_query_is_tokenized_like_documents(self, greek_kb: KnowledgeBase) -> None:
        assert [h.id for h in greek_kb.search("The ALPHAS!")] == ["d1", "d2"]

    def test_repeated_query_terms_do_not_inflate_scores(self, greek_kb: KnowledgeBase) -> None:
        once = greek_kb.search("alpha")
        twice = greek_kb.search("alpha alpha alpha")
        assert [h.score for h in once] == [h.score for h in twice]

    def test_k_limits_results(self, greek_kb: KnowledgeBase) -> None:
        assert len(greek_kb.search("alpha beta", k=1)) == 1

    def test_ties_broken_by_id(self, tmp_kb: KnowledgeBase, make_paper: PaperFactory) -> None:
        tmp_kb.upsert_papers(
            [
                make_paper(id="b", title="identical words", abstract="x"),
                make_paper(id="a", title="identical words", abstract="x"),
            ]
        )
        assert [h.id for h in tmp_kb.search("identical")] == ["a", "b"]


class TestEdgeCases:
    def test_no_matching_terms(self, greek_kb: KnowledgeBase) -> None:
        assert greek_kb.search("omega") == []

    def test_empty_and_stopword_only_queries(self, greek_kb: KnowledgeBase) -> None:
        assert greek_kb.search("") == []
        assert greek_kb.search("   ") == []
        assert greek_kb.search("the of and") == []

    def test_punctuation_and_sql_metacharacters_are_harmless(self, greek_kb: KnowledgeBase) -> None:
        assert [h.id for h in greek_kb.search("alpha'; DROP TABLE papers; --")] == ["d1", "d2"]
        assert greek_kb.search('"%_*()') == []
        assert greek_kb.stats().doc_count == 3

    def test_empty_kb(self, tmp_kb: KnowledgeBase) -> None:
        assert tmp_kb.search("anything") == []

    @pytest.mark.parametrize("k", [0, -1])
    def test_invalid_k_rejected(self, greek_kb: KnowledgeBase, k: int) -> None:
        with pytest.raises(ValueError, match="k must be >= 1"):
            greek_kb.search("alpha", k=k)

    def test_very_long_query(self, greek_kb: KnowledgeBase) -> None:
        query = " ".join(f"word{i}" for i in range(5000)) + " alpha"
        assert [h.id for h in greek_kb.search(query)] == ["d1", "d2"]

    def test_huge_distinct_term_query_does_not_raise(self, greek_kb: KnowledgeBase) -> None:
        query = " ".join(f"w{i}" for i in range(40000)) + " alpha"
        assert [h.id for h in greek_kb.search(query)] == ["d1", "d2"]
        assert isinstance(greek_kb.search(" ".join(f"w{i}" for i in range(40000))), list)


class TestFilters:
    @pytest.fixture
    def filtered_kb(self, tmp_kb: KnowledgeBase, make_paper: PaperFactory) -> KnowledgeBase:
        tmp_kb.upsert_papers(
            [
                make_paper(
                    id="old-cl",
                    title="transformers",
                    categories=["cs.CL"],
                    published=datetime(2024, 1, 10, tzinfo=UTC),
                ),
                make_paper(
                    id="new-ai",
                    title="transformers",
                    categories=["cs.AI", "cs.LG"],
                    published=datetime(2024, 3, 1, 0, 0, tzinfo=UTC),
                ),
                make_paper(
                    id="new-cv",
                    title="transformers",
                    categories=["cs.CV"],
                    published=datetime(2024, 3, 5, 23, 59, tzinfo=UTC),
                ),
            ]
        )
        return tmp_kb

    def test_category_filter_matches_any(self, filtered_kb: KnowledgeBase) -> None:
        ids = {h.id for h in filtered_kb.search("transformers", categories=["cs.LG", "cs.CV"])}
        assert ids == {"new-ai", "new-cv"}

    def test_empty_category_list_means_no_filter(self, filtered_kb: KnowledgeBase) -> None:
        assert len(filtered_kb.search("transformers", categories=[])) == 3

    def test_unknown_but_valid_category_returns_nothing(self, filtered_kb: KnowledgeBase) -> None:
        assert filtered_kb.search("transformers", categories=["math.CO"]) == []

    def test_malformed_category_rejected(self, filtered_kb: KnowledgeBase) -> None:
        with pytest.raises(ValueError, match="invalid arXiv categories"):
            filtered_kb.search("transformers", categories=["cs.AI", "not a category"])

    def test_since_is_inclusive_of_the_whole_day(self, filtered_kb: KnowledgeBase) -> None:
        ids = {h.id for h in filtered_kb.search("transformers", since=date(2024, 3, 1))}
        assert ids == {"new-ai", "new-cv"}

    def test_since_after_everything(self, filtered_kb: KnowledgeBase) -> None:
        assert filtered_kb.search("transformers", since=date(2025, 1, 1)) == []

    def test_filters_combine(self, filtered_kb: KnowledgeBase) -> None:
        hits = filtered_kb.search(
            "transformers", categories=["cs.CL", "cs.CV"], since=date(2024, 2, 1)
        )
        assert [h.id for h in hits] == ["new-cv"]


class TestHitShape:
    def test_hit_fields_and_snippet(self, tmp_kb: KnowledgeBase, small_corpus: list[Paper]) -> None:
        tmp_kb.upsert_papers(small_corpus)
        hit = tmp_kb.search("conformer speech recognition", k=1)[0]
        assert hit.id == "2404.10007"
        assert hit.title == "Streaming Speech Recognition with Conformer Encoders"
        assert hit.published == datetime(2024, 4, 23, 12, 0, tzinfo=UTC)
        assert hit.score > 0
        assert "speech recognition" in hit.snippet
        assert len(hit.snippet) <= 250
