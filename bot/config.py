"""
Config loader — loads all values from environment variables.
See .env.example for the list of variables that need to be set.

Automatically loads .env via python-dotenv (if a .env file exists at the project root).
Python must be run from the project root (e.g. `python -m bot.main`), not from inside bot/.
"""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _require(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise RuntimeError(f"Missing required env var: {name}")
    return val


@dataclass
class Config:
    # Discord
    discord_token: str

    # Hack Club AI Proxy (OpenAI-compatible, free)
    llm_base_url: str
    llm_api_key: str
    llm_model: str

    # STT/TTS endpoints — by default runs local-gpu-service/ on this machine ($0)
    # Can be changed to a Modal URL to use a cloud GPU instead (incurs cost).
    modal_stt_url: str
    modal_tts_url: str

    # Cloudflare (Vectorize + Workers AI for embeddings)
    cf_account_id: str
    cf_api_token: str
    cf_vectorize_index: str
    cf_embedding_model: str
    # Minimum cosine similarity value accepted as "a real character match" during lookup
    # (find_character) — without this threshold, the system would always return the top-ranked
    # match even when the query has nothing to do with any character actually in the database
    # (e.g. searching "Verity" when the database only has Jax would incorrectly return Jax).
    cf_character_match_threshold: float

    # Behaviour
    summarize_every_n_turns: int
    talk_record_seconds: int
    memory_dump_dir: str

    # Speech language — "en" is currently in use (faster, CPU models are easier to find).
    # "th" (Typhoon Thai LLM + translation pipeline) is parked as a disabled feature, code not removed.
    # Can be switched back by setting SPEECH_LANGUAGE=th in .env (requires redoing Spike 2 to
    # check Thai audio quality first).
    speech_language: str
    typhoon_enabled: bool  # For future use — currently always False, not actually implemented, just reserved.
    translation_enabled: bool  # For future use — the Bert-based translation pipeline discussed early on, not yet implemented.

    # Interrupt (cancels in-flight generation) — can be toggled per session via the UI.
    # This value is just the default used when creating a new session.
    interrupt_default_enabled: bool

    # Folder holding character reference audio files (relative to the project root where
    # `python -m bot.main` is run). Uses the same path that local-gpu-service/tts_server.py
    # looks for (that value is relative to local-gpu-service/ instead).
    characters_dir: str

    # Folder holding per-session summary data (character/topic/time/pause count etc.) as JSON.
    # Intended as a dataset for future AI finetuning (a file is written every time
    # Export/End Session is triggered).
    session_log_dir: str

    # Full path to ffmpeg.exe — defaults to just "ffmpeg" (relies on PATH), but PATH entries
    # added by a recent winget install often don't propagate to processes that were already
    # running before the install (you need to open a new terminal every time to pick it up).
    # Set FFMPEG_PATH to an absolute path directly in .env to avoid this issue permanently
    # (find the path with `where.exe ffmpeg` in PowerShell).
    ffmpeg_path: str

    @classmethod
    def load(cls) -> "Config":
        return cls(
            discord_token=_require("DISCORD_BOT_TOKEN"),
            llm_base_url=os.environ.get("LLM_BASE_URL", "https://ai.hackclub.com/proxy/v1"),
            # Supports multiple OpenAI-compatible providers (Hack Club/Gemini/OpenAI, etc.) —
            # LLM_API_KEY is the primary name; if not set, falls back to HACKCLUB_API_KEY
            # (backward-compat with older .env files that were set up back when only the
            # Hack Club Proxy was used).
            llm_api_key=os.environ.get("LLM_API_KEY") or _require("HACKCLUB_API_KEY"),
            llm_model=os.environ.get("LLM_MODEL", "qwen/qwen3-32b"),
            modal_stt_url=_require("MODAL_STT_URL"),
            modal_tts_url=_require("MODAL_TTS_URL"),
            cf_account_id=_require("CF_ACCOUNT_ID"),
            cf_api_token=_require("CF_API_TOKEN"),
            cf_vectorize_index=os.environ.get("CF_VECTORIZE_INDEX", "characters-index"),
            cf_embedding_model=os.environ.get("CF_EMBEDDING_MODEL", "@cf/baai/bge-base-en-v1.5"),
            cf_character_match_threshold=float(os.environ.get("CF_CHARACTER_MATCH_THRESHOLD", "0.72")),
            summarize_every_n_turns=int(os.environ.get("SUMMARIZE_EVERY_N_TURNS", "5")),
            talk_record_seconds=int(os.environ.get("TALK_RECORD_SECONDS", "6")),
            memory_dump_dir=os.environ.get("MEMORY_DUMP_DIR", "./memory_dumps"),
            speech_language=os.environ.get("SPEECH_LANGUAGE", "en"),
            typhoon_enabled=os.environ.get("TYPHOON_ENABLED", "false").lower() == "true",
            translation_enabled=os.environ.get("TRANSLATION_ENABLED", "false").lower() == "true",
            interrupt_default_enabled=os.environ.get("INTERRUPT_DEFAULT_ENABLED", "false").lower() == "true",
            characters_dir=os.environ.get("CHARACTERS_DIR", "data-pipeline/characters"),
            session_log_dir=os.environ.get("SESSION_LOG_DIR", "./session_logs"),
            ffmpeg_path=os.environ.get("FFMPEG_PATH", "ffmpeg"),
        )


config = Config.load()
