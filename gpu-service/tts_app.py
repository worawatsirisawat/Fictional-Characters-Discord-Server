"""
Modal GPU service — Text-to-Speech (GPT-SoVITS, zero-shot voice cloning)

Concept: no need to finetune a model per character — use the GPT-SoVITS pretrained base
and do zero-shot cloning from a short reference audio file (reference audio, 5-30 sec)
per character. Files are placed in a Modal Volume named "character-voices", structured as:

    /characters/<character_id>/reference.wav
    /characters/<character_id>/reference.txt   (the text spoken in reference.wav)

Upload files to the volume with: modal volume put character-voices ./local/jax/reference.wav /jax/reference.wav

Important notes (Spike 1/2 must be done before real deploy — see pre-development-plan.md):
- The import path of GPT_SoVITS.TTS_infer_pack.TTS may differ depending on the cloned version.
  Check against the actual repo as of the clone date and adjust the import accordingly.
- Thai audio quality via GPT-SoVITS hasn't been validated yet (Spike 2) — this model wasn't
  built specifically for Thai.
"""
import modal

app = modal.App("discord-voice-ai-tts")

voices_volume = modal.Volume.from_name("character-voices", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git")
    .run_commands(
        "git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS.git /opt/GPT-SoVITS",
    )
    .pip_install(
        "torch>=2.2.0",
        "torchaudio>=2.2.0",
        "fastapi",
        "soundfile",
        "numpy",
    )
    .run_commands(
        # install GPT-SoVITS's own dependencies from the cloned requirements.txt
        "pip install -r /opt/GPT-SoVITS/requirements.txt",
    )
    .pip_install("huggingface_hub")
    .run_commands(
        # pull pretrained weights from the official HF repo (lj1995/GPT-SoVITS) into the folder the repo expects
        # (the repo's structure changed — tools/download_pretrained_models.py no longer exists)
        "python -c \"from huggingface_hub import snapshot_download; "
        "snapshot_download('lj1995/GPT-SoVITS', local_dir='/opt/GPT-SoVITS/GPT_SoVITS/pretrained_models')\"",
    )
)


@app.cls(
    image=image,
    gpu="L4",
    volumes={"/characters": voices_volume},
    min_containers=0,
    scaledown_window=120,
)
class GPTSoVITS:
    @modal.enter()
    def load_model(self):
        import sys

        sys.path.insert(0, "/opt/GPT-SoVITS")
        # TODO: adjust the import based on the actual repo version cloned at image build time
        from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config  # type: ignore

        cfg = TTS_Config("/opt/GPT-SoVITS/GPT_SoVITS/configs/tts_infer.yaml")
        self.tts = TTS(cfg)

    @modal.method()
    def synthesize(self, text: str, character_id: str) -> bytes:
        import io
        import os

        import soundfile as sf

        ref_wav = f"/characters/{character_id}/reference.wav"
        ref_txt_path = f"/characters/{character_id}/reference.txt"
        if not os.path.exists(ref_wav):
            raise FileNotFoundError(
                f"Reference audio file for character '{character_id}' not found at {ref_wav} "
                "— upload it via `modal volume put character-voices ...` first"
            )
        ref_text = ""
        if os.path.exists(ref_txt_path):
            ref_text = open(ref_txt_path, encoding="utf-8").read().strip()

        result = self.tts.run(
            {
                "text": text,
                "text_lang": "th",
                "ref_audio_path": ref_wav,
                "prompt_text": ref_text,
                "prompt_lang": "th",
            }
        )
        # result: (sample_rate, numpy_array) per GPT-SoVITS TTS.run convention
        sr, audio = result
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV")
        return buf.getvalue()


@app.function(image=image, volumes={"/characters": voices_volume})
@modal.fastapi_endpoint(method="POST")
async def synthesize_endpoint(request):
    from fastapi import Response

    body = await request.json()
    text = body["text"]
    character_id = body["character_id"]
    audio_bytes = GPTSoVITS().synthesize.remote(text, character_id)
    return Response(content=audio_bytes, media_type="audio/wav")
