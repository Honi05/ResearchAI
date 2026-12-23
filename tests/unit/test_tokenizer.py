import pytest

from radar.kb.tokenizer import STOPWORDS, stem, tokenize


class TestStem:
    @pytest.mark.parametrize(
        ("word", "expected"),
        [
            ("models", "model"),
            ("transformers", "transformer"),
            ("studies", "study"),
            ("classes", "class"),
            ("approaches", "approach"),
            ("boxes", "box"),
            ("images", "image"),
            ("learning", "learn"),
            ("training", "train"),
            ("trained", "train"),
            ("embedding", "embed"),
            ("embeddings", "embed"),
            ("embedded", "embed"),
            ("running", "run"),
            ("efficiently", "efficient"),
            ("applied", "apply"),
        ],
    )
    def test_suffixes(self, word: str, expected: str) -> None:
        assert stem(word) == expected

    @pytest.mark.parametrize(
        "word",
        ["class", "corpus", "analysis", "attention", "string", "using", "used", "bert", "gpt-4"],
    )
    def test_words_left_alone(self, word: str) -> None:
        assert stem(word) == word

    def test_short_tokens_unchanged(self) -> None:
        assert stem("is") == "is"
        assert stem("ids") == "ids"

    def test_tokens_with_digits_never_stemmed(self) -> None:
        assert stem("llama-3s") == "llama-3s"
        assert stem("100ms") == "100ms"

    def test_idempotent_on_stemmed_terms(self) -> None:
        for w in ["model", "learn", "train", "embed", "study", "class", "efficient"]:
            assert stem(stem(w)) == stem(w)


class TestTokenize:
    def test_lowercases_and_drops_stopwords(self) -> None:
        assert tokenize("The Transformer is all you need") == ["transformer", "need"]

    def test_keeps_hyphenated_terms_with_digits(self) -> None:
        assert tokenize("GPT-4 beats LLaMA-3 and gpt-3.5") == [
            "gpt-4",
            "beat",
            "llama-3",
            "gpt-3.5",
        ]

    def test_splits_hyphenated_words_without_digits(self) -> None:
        assert tokenize("self-attention state-of-the-art") == ["self", "attention", "state", "art"]

    def test_numbers_kept(self) -> None:
        assert tokenize("trained on 128 GPUs for 3.5 days in 2024") == [
            "train",
            "128",
            "gpus",  # "-us" endings are protected (corpus, status), a known light-stemmer quirk
            "3.5",
            "day",
            "2024",
        ]

    def test_sentence_punctuation_is_not_part_of_token(self) -> None:
        assert tokenize("We use BERT. Results improve, e.g. accuracy!") == [
            "use",
            "bert",
            "result",
            "improve",
            "accuracy",
        ]

    def test_nfkc_normalizes_compatibility_characters(self) -> None:
        # Fullwidth "GPT-4" (U+FF27 U+FF30 U+FF34 - U+FF14) and the "fi" ligature (U+FB01).
        fullwidth = "".join(chr(c) for c in (0xFF27, 0xFF30, 0xFF34)) + "-" + chr(0xFF14)
        assert tokenize(f"{fullwidth} {chr(0xFB01)}ne-tuning") == ["gpt-4", "fine", "tun"]

    def test_unicode_letters_survive(self) -> None:
        assert tokenize("Café réseau") == ["café", "réseau"]

    def test_underscores_and_symbols_split(self) -> None:
        assert tokenize("snake_case foo/bar x+y") == ["snake", "case", "foo", "bar"]

    def test_single_letters_dropped_but_single_digits_kept(self) -> None:
        assert tokenize("a b c 7") == ["7"]

    def test_empty_whitespace_and_only_stopwords(self) -> None:
        assert tokenize("") == []
        assert tokenize("   \n\t ") == []
        assert tokenize("the of and") == []

    def test_duplicates_and_order_preserved(self) -> None:
        assert tokenize("graph graph neural graph") == ["graph", "graph", "neural", "graph"]

    def test_query_terms_match_document_terms(self) -> None:
        doc = "Fine-tuning LLaMA-3 models with retrieval-augmented generation"
        assert set(tokenize("llama-3 model retrieval")) <= set(tokenize(doc))


def test_stopwords_are_lowercase_and_nonempty() -> None:
    assert len(STOPWORDS) > 100
    assert all(w == w.lower() for w in STOPWORDS)
    assert "the" in STOPWORDS and "transformer" not in STOPWORDS
