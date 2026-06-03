"""
Central settings — reads from .env via pydantic-settings.
Import settings from here everywhere. Never import os.environ directly.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repo root


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Database ────────────────────────────────────────────────
    DATABASE_URL: str = f"sqlite:///{ROOT}/opinion_mining.db"

    # ── Model paths ─────────────────────────────────────────────
    MODEL_PATH: str = str(ROOT / "models" / "best_model")
    BASELINE_PATH: str = str(ROOT / "models" / "baselines")

    # ── Hardware ────────────────────────────────────────────────
    DEVICE: str = "cpu"
    INFERENCE_BATCH_SIZE: int = 32

    # ── API ─────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    LOG_LEVEL: str = "info"
    MAX_REVIEWS_PER_REQUEST: int = 500
    CORS_ORIGINS: str = "*"

    # ── HuggingFace ─────────────────────────────────────────────
    HF_TOKEN: str = ""

    # ── Data paths (derived) ─────────────────────────────────────
    @property
    def DATA_RAW(self) -> Path:
        return ROOT / "data" / "raw"

    @property
    def DATA_PROCESSED(self) -> Path:
        return ROOT / "data" / "processed"

    @property
    def MODELS_RESULTS(self) -> Path:
        return ROOT / "models" / "results"

    @property
    def cors_origins_list(self) -> list[str]:
        if self.CORS_ORIGINS == "*":
            return ["*"]
        return [o.strip() for o in self.CORS_ORIGINS.split(",")]


settings = Settings()
