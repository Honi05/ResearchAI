import pytest
from pydantic import ValidationError

from radar.api.schemas import AskRequest, IngestRequest, error_messages


def test_ask_request_strips_and_bounds() -> None:
    assert AskRequest(question="  what is BM25?  ").question == "what is BM25?"
    with pytest.raises(ValidationError):
        AskRequest(question="   ")
    with pytest.raises(ValidationError):
        AskRequest(question="x" * 2001)


def test_ask_request_thread_id_shape() -> None:
    assert AskRequest(question="q", thread_id="abc_123-X").thread_id == "abc_123-X"
    with pytest.raises(ValidationError):
        AskRequest(question="q", thread_id="../etc")


@pytest.mark.parametrize("value", [1, 200, "50"])
def test_ingest_max_results_in_bounds(value: object) -> None:
    assert (
        1
        <= IngestRequest.model_validate({"category": "cs.CL", "max_results": value}).max_results
        <= 200
    )


@pytest.mark.parametrize("value", [0, 201, -5, "abc"])
def test_ingest_max_results_out_of_bounds(value: object) -> None:
    with pytest.raises(ValidationError) as ei:
        IngestRequest.model_validate({"category": "cs.CL", "max_results": value})
    assert error_messages(ei.value)[0].startswith("max_results: ")


def test_ingest_blank_max_results_uses_default() -> None:
    assert IngestRequest.model_validate({"category": "cs.CL", "max_results": ""}).max_results == 50


@pytest.mark.parametrize("cat", ["cs.CL", "math", "astro-ph.GA", "  cs.AI  "])
def test_ingest_valid_categories(cat: str) -> None:
    assert IngestRequest(category=cat).category == cat.strip()


@pytest.mark.parametrize("cat", ["CS AI", "cs.CL; DROP", "1234", "cs..CL"])
def test_ingest_invalid_categories(cat: str) -> None:
    with pytest.raises(ValidationError) as ei:
        IngestRequest(category=cat)
    assert error_messages(ei.value) == [
        "category: must look like an arXiv category, e.g. cs.CL or math"
    ]


def test_ingest_requires_category_or_query() -> None:
    with pytest.raises(ValidationError) as ei:
        IngestRequest.model_validate({"category": "  ", "query": ""})
    assert error_messages(ei.value) == ["give a category, a search query, or both"]
    assert IngestRequest(query="retrieval augmented generation").category is None
