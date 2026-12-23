"""Request models for the JSON/form API."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from radar.kb.categories import is_valid_category

MAX_QUESTION_CHARS = 2000
MAX_INGEST_RESULTS = 200

ThreadId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
    ]
    thread_id: ThreadId | None = None


class IngestRequest(BaseModel):
    category: str | None = None
    query: Annotated[str, StringConstraints(max_length=300)] | None = None
    max_results: int = Field(default=50, ge=1, le=MAX_INGEST_RESULTS)

    @field_validator("category", "query", mode="before")
    @classmethod
    def _blank_to_none(cls, v: object) -> object:
        if isinstance(v, str):
            v = v.strip()
            return v or None
        return v

    @field_validator("max_results", mode="before")
    @classmethod
    def _blank_max_results(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return 50
        return v

    @field_validator("category")
    @classmethod
    def _known_shape(cls, v: str | None) -> str | None:
        if v is not None and not is_valid_category(v):
            raise ValueError("must look like an arXiv category, e.g. cs.CL or math")
        return v

    @model_validator(mode="after")
    def _needs_category_or_query(self) -> Self:
        if self.category is None and self.query is None:
            raise ValueError("give a category, a search query, or both")
        return self


def error_messages(exc: ValidationError) -> list[str]:
    """Human-readable one-liners: 'max_results: Input should be less than or equal to 200'."""
    out: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        msg = str(err["msg"]).removeprefix("Value error, ")
        out.append(f"{loc}: {msg}" if loc else msg)
    return out
