import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing {name}: add it to .env (see .env.example)")
    return value


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    tavily_api_key: str | None
    groq_model: str
    search_backend:str
    searxng_url:str
    verify_model:str
    google_fact_check_api_key: str | None = None


settings = Settings(
    groq_api_key=_required("GROQ_API_KEY"),
    tavily_api_key=os.getenv("TAVILY_API_KEY"),
    groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    search_backend=os.getenv("SEARCH_BACKEND", "tavily"),
    searxng_url=os.getenv("SEARXNG_URL", "http://localhost:8888"),
    verify_model=os.getenv("VERIFY_MODEL","openai/gpt-oss-120b"),
    google_fact_check_api_key=os.getenv("GOOGLE_FACT_CHECK_API_KEY", "").strip() or None,
)
