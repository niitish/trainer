from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Personal Trainer"
    debug: bool = False
    web_dir: Path = PROJECT_ROOT / "web"
    videos_dir: Path = PROJECT_ROOT / "videos"
    jobs_dir: Path = PROJECT_ROOT / "jobs"
    pose_model_path: Path = PROJECT_ROOT / "models" / "pose_landmarker_heavy.task"
    opencode_api_key: SecretStr | None = None
    opencode_base_url: str = "https://opencode.ai/inference/go/openai/v1"
    opencode_model: str = "deepseek-v4.1-flash"


@lru_cache
def get_settings() -> Settings:
    return Settings()
