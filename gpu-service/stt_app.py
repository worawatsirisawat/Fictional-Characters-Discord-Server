"""
Modal GPU service — Speech-to-Text (Thonburian Whisper, Thai-specialized)

Deploy: modal deploy gpu-service/stt_app.py
Take the resulting URL (https://<workspace>--discord-voice-ai-stt-transcribe-endpoint.modal.run (check the real endpoint name from the `modal deploy` output))
and put it into the bot's MODAL_STT_URL env var

keep_warm can be adjusted per ADR-001/002 — only enable it during hours the server is actually
active to control cost (change min_containers to 1 at real deploy time if a warm pool is needed)
"""
import io

import modal

app = modal.App("discord-voice-ai-stt")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "transformers>=4.42.0",
        "torch>=2.2.0",
        "torchaudio>=2.2.0",
        "soundfile",
        "accelerate",
        "fastapi",
    )
)

MODEL_ID = "biodatlab/whisper-th-medium-combined"  # Thonburian Whisper


@app.cls(
    image=image,
    gpu="L4",
    min_containers=0,  # set to 1 during active hours to keep-warm
    scaledown_window=120,  # seconds before scale-to-zero after idle
)
class Whisper:
    @modal.enter()
    def load_model(self):
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=MODEL_ID,
            device=device,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )

    @modal.method()
    def transcribe(self, wav_bytes: bytes, language: str = "th") -> str:
        import soundfile as sf

        audio, sr = sf.read(io.BytesIO(wav_bytes))
        result = self.pipe(
            {"array": audio, "sampling_rate": sr},
            generate_kwargs={"language": language, "task": "transcribe"},
        )
        return result["text"]


@app.function(image=image)
@modal.fastapi_endpoint(method="POST")
async def transcribe_endpoint(request):
    """HTTP endpoint: POST raw wav bytes, query param ?language=th"""
    from fastapi.responses import JSONResponse

    wav_bytes = await request.body()
    language = request.query_params.get("language", "th")
    text = Whisper().transcribe.remote(wav_bytes, language=language)
    return JSONResponse({"text": text})
