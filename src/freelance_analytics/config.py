"""Runtime configuration, sourced entirely from the environment.

No credentials live in the codebase. The marketplace scraper needs a logged-in
session; supply it at runtime via a ``.env`` file (see ``.env.example``) or real
environment variables. Nothing here is committed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Repo root = two levels up from this file (src/freelance_analytics/config.py).
ROOT = Path(__file__).resolve().parents[2]

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def _path(env: str, default: Path) -> Path:
    return Path(os.getenv(env, str(default)))


@dataclass(frozen=True)
class Settings:
    """All knobs in one place; override any via environment variable."""

    # --- Marketplace session (required for the marketplace scraper) ---
    marketplace_cookie: str = field(
        default_factory=lambda: os.getenv("MARKETPLACE_COOKIE", "")
    )
    marketplace_user_agent: str = field(
        default_factory=lambda: os.getenv("MARKETPLACE_USER_AGENT", DEFAULT_USER_AGENT)
    )

    # --- Optional API keys (analysis / LLM steps) ---
    huggingface_api_key: str = field(
        default_factory=lambda: os.getenv("HUGGINGFACE_API_KEY", "")
    )

    # --- Filesystem layout ---
    raw_dir: Path = field(default_factory=lambda: _path("DATA_RAW_DIR", ROOT / "data" / "raw"))
    marketplace_out_dir: Path = field(
        default_factory=lambda: _path("MARKETPLACE_OUT_DIR", ROOT / "data" / "raw" / "marketplace")
    )
    board_a_out_dir: Path = field(
        default_factory=lambda: _path("BOARD_A_OUT_DIR", ROOT / "data" / "raw" / "board_a")
    )
    board_b_out_dir: Path = field(
        default_factory=lambda: _path("BOARD_B_OUT_DIR", ROOT / "data" / "raw" / "board_b")
    )

    def require_marketplace_session(self) -> None:
        """Fail loudly if the marketplace scraper is run without a session."""
        if not self.marketplace_cookie:
            raise RuntimeError(
                "MARKETPLACE_COOKIE is not set. Copy .env.example to .env and paste a "
                "logged-in session cookie before running the marketplace scraper."
            )


settings = Settings()
