"""Environment-driven settings. Decision thresholds and rules live in rules/rules.yaml, not here."""
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent


def _env_bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes")


def local_host(host):
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("the unauthenticated demo must stay on loopback")
    return host


def local_url(url):
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or parsed.username is not None:
        raise ValueError("expected a loopback HTTP(S) URL without credentials")
    local_host(parsed.hostname)
    return url


class Settings:
    DATASET_PATH = Path(os.getenv("DATASET_PATH", ROOT / "synthetic_fraud_dataset.csv"))
    ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts"))
    RULES_PATH = Path(os.getenv("RULES_PATH", ROOT / "rules" / "rules.yaml"))
    PROPOSALS_PATH = Path(os.getenv("PROPOSALS_PATH", ARTIFACTS_DIR / "rule_proposals.json"))
    CASE_STORE_DIR = Path(os.getenv("CASE_STORE_DIR", ARTIFACTS_DIR / "case_store"))
    EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "tfidf")  # tfidf (offline) | minilm (downloads model)
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    LLM_BACKEND = os.getenv("LLM_BACKEND", "deterministic")  # deterministic (template, offline) | ollama
    MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "2"))  # simultaneous copilot investigations
    OLLAMA_BASE_URL = local_url(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", os.getenv("LLM_MODEL", "gemma2:2b"))
    OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))

    HOST = local_host(os.getenv("HOST", "127.0.0.1"))
    PORT = int(os.getenv("PORT", "8000"))
    DEBUG = _env_bool("DEBUG", "false")
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    CORS_ORIGINS = [o.strip() for o in os.getenv(
        "CORS_ORIGINS", "http://localhost:7860,http://127.0.0.1:7860").split(",") if o.strip()]

    API_BASE_URL = local_url(os.getenv("API_BASE_URL", f"http://localhost:{PORT}"))
    SIMULATOR_ENABLED = _env_bool("SIMULATOR_ENABLED", "false")
    REDIS_PORT = int(os.getenv("REDIS_PORT", "0"))  # optional loopback projection
    SIMULATOR_INTERVAL = float(os.getenv("SIMULATOR_INTERVAL", "3"))


settings = Settings()
