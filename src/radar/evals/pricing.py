"""Estimated cost per model from a user-maintained price table (USD per 1M tokens)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel

DEFAULT_PRICES_PATH = Path("eval/prices.yaml")


class Price(BaseModel):
    input: float
    output: float


def load_prices(path: Path = DEFAULT_PRICES_PATH) -> dict[str, Price]:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(spec): Price.model_validate(value) for spec, value in raw.items()}


def price_for(model_spec: str, prices: dict[str, Price]) -> Price | None:
    """Exact spec first, then a provider wildcard such as "ollama:*"."""
    if model_spec in prices:
        return prices[model_spec]
    provider = model_spec.split(":", 1)[0]
    return prices.get(f"{provider}:*")


def estimate_cost(
    model_spec: str, tokens_in: int, tokens_out: int, prices: dict[str, Price]
) -> float | None:
    price = price_for(model_spec, prices)
    if price is None:
        return None
    return (tokens_in * price.input + tokens_out * price.output) / 1_000_000
