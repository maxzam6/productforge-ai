from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
    base_url: str = "https://api.deepseek.com"
    api_key: str | None = os.getenv("DEEPSEEK_API_KEY")
    max_iterations: int = 3
    max_model_calls: int = 18
    max_runtime_seconds: int = 180
    quality_threshold: float = 75.0

