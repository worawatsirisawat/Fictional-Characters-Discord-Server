"""
Local TTS server — speed-first, purely on CPU (no GPU/CUDA)
Run: uvicorn tts_server:app --host 0.0.0.0 --port 8002

TTS_ENGINE (env var) can be set to 2 options:
  - "piper" (default, recommended) — Piper TTS, a very lightweight model, synthesizes
    at near real-time speed on CPU (~1-2 sec/short sentence) but is "not" true voice
    cloning of the actual character voice — it uses the voice from the downloaded
    Piper model instead (pitch/speed adjustable but doesn't clone the original voice).
  - "gpt_sovits" (opt-in) — GPT-SoVITS, zero-shot voice cloning that sounds like the
    actual character, but very slow on CPU (10-60+ sec per sentence). Only enable it
    when you actually need an accurate voice. Set TTS_ENGINE=gpt_sovits in .env if
    needed (GPT-SoVITS must already be set up as before).

Per-character reference audio files (used only with gpt_sovits) live at
data-pipeline/characters/<character_id>_voice/reference.wav

Per-character Piper voice models (optional) live at
data-pipeline/characters/<character_id>_voice/piper_model.onnx (+ paired .onnx.json)
If no character-specific file exists, the shared default model is used (PIPER_DEFAULT_MODEL)
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
import wave

import soundfile as sf
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

# Load local-gpu-service/.env (if present) so settings like TTS_ENGINE can persist
# without having to set $env:TTS_ENGINE every time you open a new terminal before running uvicorn
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Convert to absolute path at import time (before any chdir happens in load_model())
GPT_SOVITS_DIR = os.path.abspath(os.environ.get("GPT_SOVITS_DIR", "./GPT-SoVITS"))
CHARACTERS_DIR = os.path.abspath(
    os.environ.get("CHARACTERS_DIR", "../data-pipeline/characters")
)
NUM_THREADS = int(os.environ.get("TTS_CPU_THREADS", str(os.cpu_count() or 4)))
DEFAULT_LANGUAGE = os.environ.get("SPEECH_LANGUAGE", "en")

# GPT-SoVITS sampling settings — the FIXED, global baseline used for every character unless
# overridden (see below). Only used when TTS_ENGINE=gpt_sovits. The library's own defaults are
# seed=-1 (a brand new random seed every single call) and temperature=1 (fairly high sampling
# variance) — that combination is the most likely cause of occasional "hoarse"/rough-sounding
# output, since every reply is a fresh random draw and every so often that draw just sounds bad.
# These fixed values trade a little expressiveness for consistency and are meant to be a safe
# baseline that behaves reasonably across any reference voice, not tuned to one specific character.
GPT_SOVITS_SEED = int(os.environ.get("GPT_SOVITS_SEED", "42"))
GPT_SOVITS_TEMPERATURE = float(os.environ.get("GPT_SOVITS_TEMPERATURE", "0.6"))
GPT_SOVITS_TOP_K = int(os.environ.get("GPT_SOVITS_TOP_K", "15"))
GPT_SOVITS_TOP_P = float(os.environ.get("GPT_SOVITS_TOP_P", "1.0"))
GPT_SOVITS_REPETITION_PENALTY = float(os.environ.get("GPT_SOVITS_REPETITION_PENALTY", "1.35"))
GPT_SOVITS_SPEED_FACTOR = float(os.environ.get("GPT_SOVITS_SPEED_FACTOR", "1.0"))
# "cut0" = don't split the text at all — GPT-SoVITS ships several text-splitting strategies
# (cut1="every 4 sentences", cut5="every punctuation mark", etc.) meant for long-form input,
# where each piece is synthesized as a separate segment and the results get stitched back
# together. Our replies are already capped short by the LLM system prompt (~1-2 sentences,
# ~20 words — see bot/commands/character.py), so there was never a real need for any of that,
# and it was the prime suspect for a real bug: a multi-sentence reply only had its LAST sentence
# actually spoken (e.g. a 3-sentence reply losing the first two). Forcing "cut0" makes GPT-SoVITS
# treat the whole reply as one atomic unit, which removes that entire class of segment-handling
# bug regardless of its exact root cause deep in the vendored splitting/batching code.
GPT_SOVITS_TEXT_SPLIT_METHOD = os.environ.get("GPT_SOVITS_TEXT_SPLIT_METHOD", "cut0")
_GPT_SOVITS_DEFAULTS = {
    "seed": GPT_SOVITS_SEED,
    "temperature": GPT_SOVITS_TEMPERATURE,
    "top_k": GPT_SOVITS_TOP_K,
    "top_p": GPT_SOVITS_TOP_P,
    "repetition_penalty": GPT_SOVITS_REPETITION_PENALTY,
    "speed_factor": GPT_SOVITS_SPEED_FACTOR,
    "text_split_method": GPT_SOVITS_TEXT_SPLIT_METHOD,
}
_TUNABLE_KEYS = set(_GPT_SOVITS_DEFAULTS.keys())

# "piper" = fast default, "gpt_sovits" = slow but sounds like the actual character (opt-in)
TTS_ENGINE = os.environ.get("TTS_ENGINE", "piper").strip().lower()
PIPER_DEFAULT_MODEL = os.path.abspath(
    os.environ.get("PIPER_DEFAULT_MODEL", "./piper_voices/default.onnx")
)

app = FastAPI()
_tts = None  # GPT-SoVITS instance (engine == gpt_sovits)
_piper_voices: dict[str, object] = {}  # cache: model_path -> PiperVoice (engine == piper)


def _patch_torchaudio_load():
    """Newer torchaudio versions (>=2.9 ish) removed the old backend (sox/soundfile),
    forcing torchcodec to be used instead for torchaudio.load() — but torchcodec fails
    to load libtorchcodec_core*.dll on Windows (can't find the DLL dependency, a well-known
    torchcodec issue on Windows). Avoid this whole problem by monkey-patching torchaudio.load
    to use soundfile instead (which already works reliably in this project) — must patch
    before GPT-SoVITS actually calls torchaudio.load() (during synthesize). No need to touch
    GPT-SoVITS's own files (vendor code) at all.
    """
    import torch
    import torchaudio

    def _load_via_soundfile(path, *args, **kwargs):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        # torchaudio convention: tensor shape (channels, frames) — sf returns (frames, channels)
        tensor = torch.from_numpy(data.T.copy())
        return tensor, sr

    torchaudio.load = _load_via_soundfile
    logger.info("Patched torchaudio.load() to use soundfile instead of torchcodec (avoids DLL issue on Windows)")


def _load_gpt_sovits():
    global _tts
    import torch

    torch.set_num_threads(NUM_THREADS)
    logger.info("Set torch threads = %d", NUM_THREADS)

    _patch_torchaudio_load()

    sys.path.insert(0, GPT_SOVITS_DIR)
    sys.path.insert(0, os.path.join(GPT_SOVITS_DIR, "GPT_SoVITS"))

    os.chdir(GPT_SOVITS_DIR)
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config  # type: ignore

    logger.info("Loading GPT-SoVITS (CPU, slow — may take a moment on first load)...")
    cfg_path = os.path.join("GPT_SoVITS", "configs", "tts_infer.yaml")
    cfg = TTS_Config(cfg_path)
    cfg.device = "cpu"
    _tts = TTS(cfg)
    logger.info("GPT-SoVITS model loaded and ready")


def _get_piper_voice(model_path: str):
    """Caches so the model doesn't need to be reloaded every time (Piper already loads
    fast, but caching helps even more)"""
    from piper import PiperVoice

    voice = _piper_voices.get(model_path)
    if voice is None:
        if not os.path.exists(model_path):
            return None
        logger.info("Loading Piper voice model: %s", model_path)
        voice = PiperVoice.load(model_path)
        _piper_voices[model_path] = voice
    return voice


@app.on_event("startup")
def load_model():
    if TTS_ENGINE == "gpt_sovits":
        _load_gpt_sovits()
        return

    # piper: nothing heavy needs to load at startup — loads lazily on the first request
    # that actually uses that model (faster and uses less RAM when starting the server)
    logger.info("TTS engine = piper (fast, no voice cloning) — default model: %s", PIPER_DEFAULT_MODEL)
    if not os.path.exists(PIPER_DEFAULT_MODEL):
        logger.warning(
            "Default Piper model file not found at %s — you need to download and place it "
            "before synthesis will work (see README section Piper TTS setup)",
            PIPER_DEFAULT_MODEL,
        )


def _synthesize_piper_sync(text: str, character_id: str):
    char_model = os.path.join(CHARACTERS_DIR, f"{character_id}_voice", "piper_model.onnx")
    model_path = char_model if os.path.exists(char_model) else PIPER_DEFAULT_MODEL

    voice = _get_piper_voice(model_path)
    if voice is None:
        return None, f"Piper model file not found at {model_path} (see README section Piper TTS setup)"

    # piper-tts >=1.3 renamed the method from synthesize(text, wav_file) to
    # synthesize_wav(text, wav_file) — synthesize() alone now returns a generator of
    # AudioChunk instead (doesn't write to the file directly). synthesize_wav also sets
    # the WAV header (channels/width/framerate) for you.
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return buf.getvalue(), None


def _character_tts_params_path(character_id: str) -> str:
    return os.path.join(CHARACTERS_DIR, f"{character_id}_voice", "tts_params.json")


def _load_character_tts_overrides(character_id: str) -> dict:
    """Per-character saved sampling overrides, written by the bot's /tune_voice command (see
    bot/commands/tune_voice.py) when a user finds settings that sound good for that specific
    character's reference clip and saves them. Sits on top of the fixed global
    _GPT_SOVITS_DEFAULTS baseline — if this file doesn't exist, the character just uses the
    global defaults, same as before this feature existed. Only known tunable keys are read
    (anything else in the file is ignored, in case it was hand-edited/malformed).
    """
    path = _character_tts_params_path(character_id)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return {k: v for k, v in data.items() if k in _TUNABLE_KEYS}
    except Exception:
        logger.exception("Failed to read saved tts_params.json for character '%s' — using global defaults instead", character_id)
        return {}


def _resolve_tts_params(character_id: str, request_overrides: dict | None) -> dict:
    """Layers settings from lowest to highest priority:
    1. _GPT_SOVITS_DEFAULTS — the fixed global baseline, safe across any voice
    2. the character's saved tts_params.json, if one was exported via /tune_voice
    3. request_overrides — ad-hoc values passed directly in this one /synthesize call, used by
       /tune_voice's live preview so a user can test candidate values before saving them, without
       ever touching the saved file or the global baseline.
    """
    params = dict(_GPT_SOVITS_DEFAULTS)
    params.update(_load_character_tts_overrides(character_id))
    if request_overrides:
        params.update({k: v for k, v in request_overrides.items() if k in _TUNABLE_KEYS})
    return params


def _synthesize_gpt_sovits_sync(text: str, character_id: str, language: str, tts_overrides: dict | None = None):
    ref_wav = os.path.join(CHARACTERS_DIR, f"{character_id}_voice", "reference.wav")
    ref_txt_path = os.path.join(CHARACTERS_DIR, f"{character_id}_voice", "reference.txt")

    if not os.path.exists(ref_wav):
        return None, f"Reference audio file for character '{character_id}' not found at {ref_wav}"

    ref_text = ""
    if os.path.exists(ref_txt_path):
        ref_text = open(ref_txt_path, encoding="utf-8").read().strip()

    params = _resolve_tts_params(character_id, tts_overrides)

    # TTS.run() in this version is always a generator (even with return_fragment/streaming_mode=False
    # it still yields once at the end — it doesn't return a tuple directly). Need to pull the value
    # out of the generator first.
    result_gen = _tts.run(
        {
            "text": text,
            "text_lang": language,
            "ref_audio_path": ref_wav,
            "prompt_text": ref_text,
            "prompt_lang": language,
            "return_fragment": False,
            **params,
        }
    )
    sr, audio = next(result_gen)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return buf.getvalue(), None


def _synthesize_sync(text: str, character_id: str, language: str, tts_overrides: dict | None = None):
    """Blocking CPU-bound work — must run via run_in_threadpool, otherwise it would block
    the event loop during synthesis (even more important with gpt_sovits since it's very slow).
    tts_overrides is ignored for piper (it has no equivalent sampling params to tune).
    """
    if TTS_ENGINE == "gpt_sovits":
        return _synthesize_gpt_sovits_sync(text, character_id, language, tts_overrides)
    return _synthesize_piper_sync(text, character_id)


@app.post("/synthesize")
async def synthesize(request: Request):
    body = await request.json()
    text = body["text"]
    character_id = body["character_id"]
    language = body.get("language", DEFAULT_LANGUAGE)
    tts_overrides = body.get("tts_overrides")  # optional ad-hoc preview values from /tune_voice

    wav_bytes, error = await run_in_threadpool(_synthesize_sync, text, character_id, language, tts_overrides)
    if error:
        return Response(content=error, status_code=404)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engine": TTS_ENGINE,
        "model_loaded": (_tts is not None) if TTS_ENGINE == "gpt_sovits" else True,
    }
