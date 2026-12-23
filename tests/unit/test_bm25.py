import itertools
import math

import pytest

from radar.kb.bm25 import K1, B, idf, term_score


def test_constants() -> None:
    assert K1 == 1.5
    assert B == 0.75


class TestIdf:
    def test_hand_computed_rare_term(self) -> None:
        # N=10, df=1: ln(1 + 9.5/1.5) = ln(7.333...) = 1.992430
        assert idf(10, 1) == pytest.approx(1.992430, abs=1e-6)

    def test_hand_computed_half_the_corpus(self) -> None:
        # N=10, df=5: ln(1 + 5.5/5.5) = ln 2
        assert idf(10, 5) == pytest.approx(math.log(2))

    def test_term_in_every_doc_is_small_but_positive(self) -> None:
        # N=10, df=10: ln(1 + 0.5/10.5) = 0.046520
        assert idf(10, 10) == pytest.approx(0.046520, abs=1e-6)
        assert idf(10, 10) > 0

    def test_monotonically_decreasing_in_df(self) -> None:
        values = [idf(100, df) for df in range(1, 101)]
        assert all(a > b for a, b in itertools.pairwise(values))

    def test_negative_inputs_rejected(self) -> None:
        with pytest.raises(ValueError):
            idf(-1, 0)
        with pytest.raises(ValueError):
            idf(10, -1)


class TestTermScore:
    def test_average_length_doc_with_tf1_equals_idf(self) -> None:
        # tf=1, dl=avgdl: 1*2.5 / (1 + 1.5*1) = 1.0
        assert term_score(1, 10, 10.0, 2.0) == pytest.approx(2.0)

    def test_hand_computed_long_doc(self) -> None:
        # tf=2, dl=10, avgdl=5: denom = 2 + 1.5*(0.25 + 0.75*2) = 4.625; 2*2.5/4.625 = 1.081081
        assert term_score(2, 10, 5.0, 1.0) == pytest.approx(1.081081, abs=1e-6)

    def test_hand_computed_short_doc(self) -> None:
        # tf=3, dl=4, avgdl=8: denom = 3 + 1.5*(0.25 + 0.375) = 3.9375; 3*2.5/3.9375 = 1.904762
        assert term_score(3, 4, 8.0, 1.0) == pytest.approx(1.904762, abs=1e-6)

    def test_tf_saturates_at_k1_plus_1(self) -> None:
        assert term_score(10_000, 10, 10.0, 1.0) < K1 + 1
        assert term_score(10_000, 10, 10.0, 1.0) == pytest.approx(K1 + 1, rel=1e-3)

    def test_zero_tf_scores_zero(self) -> None:
        assert term_score(0, 10, 10.0, 3.0) == 0.0

    def test_empty_index_average_length_does_not_divide_by_zero(self) -> None:
        assert term_score(1, 5, 0.0, 1.0) == pytest.approx(1.0)

    def test_b_zero_disables_length_normalisation(self) -> None:
        assert term_score(2, 100, 10.0, 1.0, b=0.0) == term_score(2, 1, 10.0, 1.0, b=0.0)

    def test_shorter_doc_scores_higher_for_same_tf(self) -> None:
        assert term_score(1, 5, 10.0, 1.0) > term_score(1, 20, 10.0, 1.0)
