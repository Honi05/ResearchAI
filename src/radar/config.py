"""Application settings loaded from environment variables (prefix ``RADAR_``) and ``.env``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RADAR_", env_file=".env", extra="ignore")

    model: str = "claude-code:sonnet"
    judge_model: str = "claude-code:sonnet"
    db_path: Path = Path("data/radar.db")
    checkpoint_path: Path = Path("data/checkpoints.db")
    mcp_transport: Literal["stdio", "http"] = "stdio"
    mcp_url: str = "http://127.0.0.1:8765/mcp"
    max_attempts: int = 2
    top_k: int = 5
    log_level: str = "INFO"


def get_settings() -> Settings:
    """Build a fresh Settings object (deliberately not cached; construction is cheap)."""
    return Settings()
