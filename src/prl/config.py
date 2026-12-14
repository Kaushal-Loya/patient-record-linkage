"""Configuration from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    seed: int = int(os.getenv("SEED", "42"))
    n_records: int = int(os.getenv("N_RECORDS", "200000"))
    data_dir: Path = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
    model_dir: Path = Path(os.getenv("MODEL_DIR", str(ROOT / "models")))
    database_url: str = os.getenv("DATABASE_URL", "postgresql://prl:prl@localhost:5432/prl")
    # GIT_SHA is set by our Docker builds; Render sets RENDER_GIT_COMMIT on its own.
    git_sha: str = os.getenv("GIT_SHA") or os.getenv("RENDER_GIT_COMMIT") or "unknown"


settings = Settings()
