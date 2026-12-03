"""Application settings, read from environment variables / a local .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    # Groq has no embeddings API, so embeddings run locally with FastEmbed (no key needed).
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    chat_model: str = os.getenv("CHAT_MODEL", "openai/gpt-oss-120b")
    temperature: float = _float("TEMPERATURE", 0.2)
    chunk_size: int = _int("CHUNK_SIZE", 1000)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 200)
    top_k: int = _int("TOP_K", 4)
    transcript_languages: list[str] = [
        lang.strip()
        for lang in os.getenv("TRANSCRIPT_LANGUAGES", "en").split(",")
        if lang.strip()
    ]
    index_dir: Path = BASE_DIR / os.getenv("INDEX_DIR", "data/indexes")
    static_dir: Path = BASE_DIR / "static"


settings = Settings()
