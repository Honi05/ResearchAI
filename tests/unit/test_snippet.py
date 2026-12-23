from radar.kb.snippet import make_snippet
from radar.kb.tokenizer import tokenize

TEXT = (
    " ".join(f"w{i}" for i in range(100))
    + " Transformers rock. "
    + " ".join(f"z{i}" for i in range(100))
)


def test_short_text_returned_whole() -> None:
    assert make_snippet("Short   abstract\nwith newline.", tokenize("abstract")) == (
        "Short abstract with newline."
    )


def test_window_starts_shortly_before_first_match() -> None:
    s = make_snippet(TEXT, tokenize("transformer"), width=60)
    assert s.startswith("... w92 w93")
    assert "Transformers rock." in s
    assert s.endswith(" ...")
    assert len(s) <= 60 + len("... ") + len(" ...")


def test_no_match_falls_back_to_start() -> None:
    s = make_snippet(TEXT, tokenize("quantum"), width=20)
    assert s.startswith("w0 w1")
    assert s.endswith(" ...")


def test_empty_text() -> None:
    assert make_snippet("", ["x"]) == ""
    assert make_snippet("   ", ["x"]) == ""


def test_single_giant_word_is_truncated() -> None:
    assert make_snippet("x" * 1000, [], width=50) == "x" * 50
