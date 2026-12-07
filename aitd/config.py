from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AITD_", env_file=".env", extra="ignore")

    model_dir: Path = Path("artifacts/models")
    results_dir: Path = Path("artifacts/runs")
    device: str = "auto"
    max_input_chars: int = 20_000
    min_words: int = 40
    cors_origins: str = "http://localhost:3000"

    @property
    def origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
