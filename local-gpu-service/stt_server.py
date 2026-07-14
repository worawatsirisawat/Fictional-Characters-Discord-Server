"""
Local STT server — faster-whisper (CTranslate2) running on CPU (replaces Modal)
Run: uvicorn stt_server:app --host 0.0.0.0 --port 8001

Uses faster-whisper (CTranslate2) instead of the transformers pipeline directly
because it's much faster on CPU (int8 quantization + optimized inference).

Speed-first: default changed from "small" (multilingual) to "base.en" (English-only)
because the English-only model is much smaller/faster than a multilingual model of
the same size (no need to carry a multi-language vocab). Trades a little accuracy
for speed, as requested (target <10 sec/turn including the whole pipeline). Can be
switched back to "small"/"medium" via STT_MODEL_ID if accuracy matters more than
speed — also added vad_filter to skip silent stretches faster (no need to run mel
spectrogram processing on segments with no speech).

Language: currently defaults to "en" (the English-only model above already forces
English anyway). The Thai path (Typhoon AI in the original plan) hasn't been removed —
can be switched back via the STT_MODEL_ID env var, e.g. set it to
"Thaweewat/whisper-th-small-ct2" + SPEECH_LANGUAGE=th in the bot's .env
(needs Spike 2 to check Thai audio quality before real use — see pre-development-plan.md)

Note: no GPU (Intel Iris Xe doesn't support CUDA) — everything runs purely on CPU.
"""
from __future__ import annotations

import io
import logging
import os

import soundfile as sf
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

# Load local-gpu-service/.env (if present) — lets you persist values like STT_MODEL_ID
# without having to set the env var every time you open a new terminal
load_dotenv()
from faster_whisper import WhisperModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# default: English-only base model (much faster than multilingual small, see reasoning above)
# Original Thai path: "Thaweewat/whisper-th-small-ct2" (disabled, not removed; switch via env)
MODEL_ID = os.environ.get("STT_MODEL_ID", "Systran/faster-whisper-base.en")
DEFAULT_LANGUAGE = os.environ.get("SPEECH_LANGUAGE", "en")
NUM_THREADS = int(os.environ.get("STT_CPU_THREADS", str(os.cpu_count() or 4)))

app = FastAPI()
_model: WhisperModel | None = None


@app.on_event("startup")
def load_model():
    global _model
    logger.info(
        "Loading model %s (CPU, int8, %d threads, may take a moment on first load)...",
        MODEL_ID, NUM_THREADS,
    )
    _model = WhisperModel(
        MODEL_ID,
        device="cpu",
        compute_type="int8",  # much faster on CPU, trading a bit of accuracy
        cpu_threads=NUM_THREADS,
    )
    logger.info("STT model loaded and ready")


def _transcribe_sync(wav_bytes: bytes, language: str) -> dict:
    """Blocking CPU-bound work (takes several seconds) — must run via run_in_threadpool,
    not awaited directly inside an async def, otherwise it would block the entire event
    loop, causing /health and other requests (e.g. another user talking at the same time)
    to hang until transcription finishes.
    """
    # dtype="float32" is required here — soundfile.read() defaults to float64 regardless of the
    # source file's actual bit depth, but the VAD model (Silero, run via onnxruntime inside
    # faster-whisper when vad_filter=True) hard-requires float32 input and throws
    # onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument ("Unexpected input data type.
    # Actual: (tensor(double)), expected: (tensor(float))") otherwise. faster-whisper's own
    # encoder also expects float32 audio in [-1, 1], so this is correct regardless of VAD.
    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    # vad_filter=True: strips silent segments before transcribing (faster since inference
    # doesn't need to run on segments with no actual speech — our recordings often have a
    # lot of silence mixed in since there's no real VAD during capture)
    segments, _info = _model.transcribe(
        audio, language=language, beam_size=1, vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
    )
    text = "".join(seg.text for seg in segments).strip()
    return {"text": text}


@app.post("/transcribe")
async def transcribe(request: Request, language: str = DEFAULT_LANGUAGE):
    wav_bytes = await request.body()
    result = await run_in_threadpool(_transcribe_sync, wav_bytes, language)
    return JSONResponse(result)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}
