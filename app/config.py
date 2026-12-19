"""Central configuration loaded from .env."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    database_url: str = os.environ["DATABASE_URL"]
    redis_url: str = os.environ["REDIS_URL"]
    max_concurrent_calls: int = int(os.environ.get("MAX_CONCURRENT_CALLS", "1"))
    ollama_base_url: str = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
    stt_engine: str = os.environ.get("STT_ENGINE", "local_cpu")
    stt_model: str = os.environ.get("STT_MODEL", "turbo")
    stt_compute_type: str = os.environ.get("STT_COMPUTE_TYPE", "int8")
    llm_engine: str = os.environ.get("LLM_ENGINE", "groq")
    groq_llm_model: str = os.environ.get("GROQ_LLM_MODEL", "qwen/qwen3.8-27b")
    groq_api_key: str = os.environ.get("GROQ_API_KEY", "")
    piper_dir: Path = BASE_DIR / "models" / "piper"
    piper_en_voice: str = os.environ.get("PIPER_EN_VOICE", "en_US-lessac-medium")
    piper_hi_voice: str = os.environ.get("PIPER_HI_VOICE", "hi_IN-priyamvada-medium")
    tts_length_scale: float = float(os.environ.get("TTS_LENGTH_SCALE", "1.15"))
    tts_sentence_silence: float = float(os.environ.get("TTS_SENTENCE_SILENCE", "0.25"))
    cache_dir: Path = BASE_DIR / "assets" / "cache"
    qdrant_url: str = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
    qdrant_collection: str = os.environ.get("QDRANT_COLLECTION", "resumes")


settings = Settings()
