"""
Modal GPU client — calls the STT/TTS endpoints deployed on Modal
(see gpu-service/stt_app.py and gpu-service/tts_app.py)

Note: both endpoints are plain HTTPS web_endpoints that Modal deploys —
the bot does not go through the Modal SDK directly, so the bot process (Fly.io)
stays as lightweight as possible with no torch/GPU deps installed at all.
"""
from __future__ import annotations

import logging

import httpx

from bot.config import config

logger = logging.getLogger(__name__)

_TIMEOUT = httpx.Timeout(300.0, connect=10.0)
# 300s (raised again from 120s) — 120s was still occasionally too short: since the cut0 fix
# forces GPT-SoVITS to synthesize a whole reply as one atomic block instead of splitting it
# into faster pieces (see local-gpu-service/tts_server.py::GPT_SOVITS_TEXT_SPLIT_METHOD), a
# longer-than-usual reply on CPU-only hardware can legitimately take a few minutes, not just
# tens of seconds. This was a real httpx.ReadTimeout hit in practice, not a hang — the server
# was still working, the client just gave up waiting first. 300s gives real headroom without
# waiting forever if the server has actually crashed (still bounded, not infinite).

# Shared client (module-level singleton) — previously a new httpx.AsyncClient() was
# created on every request, which meant a fresh TCP handshake every time even when
# hitting localhost (adding up to tens/hundreds of ms per turn). Using one shared
# client with connection pooling makes subsequent requests faster immediately (keep-alive).
_client = httpx.AsyncClient(timeout=_TIMEOUT)


async def transcribe_audio(wav_bytes: bytes, *, language: str | None = None) -> str:
    """Send an audio file (wav, 16-bit PCM) to the STT endpoint, return the transcribed text.
    language defaults to config.speech_language (currently "en"; the Thai path is disabled,
    not removed).
    """
    language = language or config.speech_language
    resp = await _client.post(
        config.modal_stt_url,
        content=wav_bytes,
        params={"language": language},
        headers={"Content-Type": "audio/wav"},
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("text", "").strip()


async def synthesize_speech(
    text: str, *, character_id: str, language: str | None = None, tts_overrides: dict | None = None
) -> bytes:
    """Send text + character_id to the TTS endpoint, return the wav bytes.
    character_id selects the prepared reference audio file for that character.
    See data-pipeline/characters/*.json for the character_id -> reference_audio_path mapping.

    tts_overrides (optional): ad-hoc GPT-SoVITS sampling values (seed/temperature/top_k/top_p/
    repetition_penalty/speed_factor) for a single call only — used by /tune_voice's live preview
    to test candidate settings without touching the character's saved tts_params.json or the
    global default. Ignored entirely when the server is running the piper engine.
    """
    language = language or config.speech_language
    payload = {"text": text, "character_id": character_id, "language": language}
    if tts_overrides:
        payload["tts_overrides"] = tts_overrides
    resp = await _client.post(config.modal_tts_url, json=payload)
    resp.raise_for_status()
    return resp.content


class InterruptedError(Exception):
    """Raised when the user clicks 'Cancel' while waiting on LLM/TTS (see bot/commands/talk.py — Interrupt toggle)"""
