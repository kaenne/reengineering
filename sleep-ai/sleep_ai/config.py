"""Environment-driven settings and constant-time internal token authentication."""

import hmac
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the SleepAI prediction and chat service."""

    base_dir: Path
    internal_api_token: str
    anthropic_api_key: str
    llm_model: str
    knowledge_base_path: Path

    @classmethod
    def from_env(cls, base_dir: Path = None) -> "Settings":
        root = base_dir or Path(__file__).resolve().parent.parent
        return cls(
            base_dir=root,
            internal_api_token=os.environ.get("INTERNAL_API_TOKEN", "").strip(),
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", "").strip(),
            llm_model=os.environ.get("LLM_MODEL", "claude-haiku-4-5-20251001").strip(),
            knowledge_base_path=root / "knowledge_base.json",
        )


def verify_internal_token(provided: str, expected: str) -> bool:
    """Constant-time verification of X-Internal-Token when protection is enabled."""
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
