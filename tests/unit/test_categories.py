import pytest

from radar.kb.categories import CATEGORY_RE, is_valid_category


@pytest.mark.parametrize("cat", ["cs.AI", "cs.CL", "math", "hep-th", "q-bio.NC", "stat.ML"])
def test_valid(cat: str) -> None:
    assert is_valid_category(cat)


@pytest.mark.parametrize(
    "cat",
    ["", "CS.AI", "cs.", ".AI", "cs.AI.x", "cs AI", "cs.AI'; DROP TABLE papers;--", "cs.AI\n"],
)
def test_invalid(cat: str) -> None:
    assert not is_valid_category(cat)


def test_regex_is_the_contract_pattern() -> None:
    assert CATEGORY_RE.pattern == r"^[a-z-]+(\.[A-Za-z-]+)?$"
