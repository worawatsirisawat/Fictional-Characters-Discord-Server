# Discord Voice AI Bot — Codebase Scaffold

This codebase supports 2 ways of running:

- **Local ($0, recommended for casual personal use)** — run STT/TTS/bot entirely on your own machine, no cost at all.
  Trade-off: latency (~10 sec–2 min per round since it runs on CPU) and your machine needs to stay on while in use.
- **Cloud (Modal + Fly.io, has cost)** — much faster, supports multiple concurrent sessions, but you pay actual GPU usage costs.

This document uses Local as the default. Cloud is kept as an alternative at the end of the document.

## Structure

```
.
├── bot/                  # Discord bot orchestration (can run both locally and on Fly.io)
├── local-gpu-service/    # STT (Whisper) + TTS (GPT-SoVITS) running on your own CPU — $0
├── gpu-service/          # Modal cloud version (optional, if you want speed/multi-user support)
├── data-pipeline/        # Run from your dev machine — scraper + build embeddings into Cloudflare Vectorize
├── docs/                 # Existing architecture/pre-dev documentation
├── .env.example
└── fly.toml              # Only used if you choose the Cloud path
```

## Local Setup ($0) — Follow this order

### 1. Data pipeline — Prepare character data (unchanged from before)

```bash
cd data-pipeline
pip install -r requirements.txt
wrangler vectorize create characters-index --dimensions=768 --metric=cosine
export CF_ACCOUNT_ID=...
export CF_API_TOKEN=...
python embed_and_index.py --dir characters/
```

### 2. Prepare the character's reference audio file

Place it at `data-pipeline/characters/<character_id>_voice/reference.wav` + `reference.txt`
(example for Jax: `data-pipeline/characters/jax_voice/reference.wav`)

The clip should be short (5-15 sec), clear audio, no music/noise overlapping, with the exact transcript of what's spoken in `reference.txt`.

### 3. Clone GPT-SoVITS onto your machine

```bash
cd local-gpu-service
git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS.git
pip install -r requirements.txt
pip install -r GPT-SoVITS/requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('lj1995/GPT-SoVITS', local_dir='GPT-SoVITS/GPT_SoVITS/pretrained_models')"
```

This step downloads a lot of data (several GB) and takes a while — just let it run.

### 4. Run the STT + TTS servers (must be kept open in 2 terminal windows)

Window 1:
```bash
cd local-gpu-service
uvicorn stt_server:app --host 0.0.0.0 --port 8001
```

Window 2 (open a new terminal):
```bash
cd local-gpu-service
uvicorn tts_server:app --host 0.0.0.0 --port 8002
```

Wait until both show "Model loaded ... ready to use" (the first run is slower since it's loading the model into RAM).

### 5. Run the bot (open terminal 3) — run only from the **project root** (not from inside `bot/`)

```bash
pip install -r bot/requirements.txt
cp .env.example .env   # first time only, then fill in real values in .env
python -m bot.main
```

There must be an `.env` file at the project root (same location as `.env.example`) with all real values filled in:
`DISCORD_BOT_TOKEN`, `HACKCLUB_API_KEY`, `CF_ACCOUNT_ID`, `CF_API_TOKEN` — `MODAL_STT_URL`/`MODAL_TTS_URL`
already default to `http://localhost:8001/transcribe` and `http://localhost:8002/synthesize`.

### 6. Discord Developer Portal

- Enable **Message Content Intent** and **Server Members Intent** in Bot settings.
- Invite the bot to your server with permissions: Connect, Speak, Send Messages, Use Slash Commands.

In total you need **3 terminals open simultaneously** the whole time you're using the bot: the STT server, the TTS server, and the bot process.

---

## Alternative: Cloud Setup (Modal + Fly.io, has cost)

### 1. Data pipeline — Prepare character data first

```bash
cd data-pipeline
pip install -r requirements.txt

# The first character (Jax) already has a seed at characters/jax.json
# To add other characters, run the scraper first, then write personality_summary yourself:
python scraper.py --url <fandom-url> --out characters/<id>.json --character-id <id>

# Create the Vectorize index for the first time (one-time operation)
wrangler vectorize create characters-index --dimensions=768 --metric=cosine

export CF_ACCOUNT_ID=...
export CF_API_TOKEN=...
python embed_and_index.py --dir characters/
```

### 2. GPU service — deploy to Modal

```bash
pip install modal
modal setup   # link to your existing account

modal deploy gpu-service/stt_app.py
modal deploy gpu-service/tts_app.py
```

Note down the URLs returned by `modal deploy` for both services (for `MODAL_STT_URL` / `MODAL_TTS_URL` in `.env`).

**Before deploying tts_app.py you must have the character's reference audio file ready** — see the next section.

### 3. Obtaining Jax's reference audio (not yet available, must prepare it yourself)

GPT-SoVITS does **zero-shot voice cloning** — no model finetuning needed, just a short audio clip
(5-15 seconds) of Jax speaking a single sentence, with **clear audio and no music/noise overlapping**, plus the exact transcript of what's spoken.

Possible sources (for personal use only, do not redistribute):
- Cut a short clip from an actual episode of The Amazing Digital Circus (pick a section where Jax speaks alone with no loud background noise). Use `ffmpeg -i episode.mp4 -ss 00:12:34 -to 00:12:44 -q:a 0 -map a jax_clip.wav`
- A soundboard website that already has character clips split into short segments (e.g. 101soundboards.com has separate Jax audio clips) — easier than cutting from a full episode since the audio is already isolated with no background.
- Someone has already made an RVC model of Jax at voice-models.com — **this is not directly compatible with GPT-SoVITS** (different architecture/format), but if you switch to an RVC-based approach in the future, a ready-made model is available.

Once you have the file, place it and upload it to a Modal Volume:

```bash
mkdir -p local_voices/jax
# Place the cut reference.wav here and write reference.txt with the exact transcript of what's spoken in that clip
echo "The text that Jax says in this clip" > local_voices/jax/reference.txt

modal volume put character-voices local_voices/jax/reference.wav jax/reference.wav
modal volume put character-voices local_voices/jax/reference.txt jax/reference.txt
```

**Important**: Complete Spike 2 from pre-development-plan.md first — test whether the Thai audio
output from GPT-SoVITS is actually intelligible (this model wasn't built specifically for Thai) before wiring it into the full system.

### 4. Bot — deploy to Fly.io

Run all fly commands from the **project root** (not from inside `bot/`), because `fly.toml` references `bot/Dockerfile` via a relative path.

```bash
fly launch --no-deploy   # first time, links the app to the existing fly.toml

fly secrets set \
  DISCORD_BOT_TOKEN=... \
  HACKCLUB_API_KEY=... \
  MODAL_STT_URL=https://... \
  MODAL_TTS_URL=https://... \
  CF_ACCOUNT_ID=... \
  CF_API_TOKEN=...

fly deploy
```

### 5. Discord Developer Portal

- Enable **Message Content Intent** and **Server Members Intent** in Bot settings.
- Invite the bot to your server with permissions: Connect, Speak, Send Messages, Use Slash Commands.

## Bot Commands

- `/character <query>` — search for and select a character (semantic search via Vectorize) — quick shortcut.
- `/session` — full button-driven flow: create a voice room (can limit participants) → search for a character → optionally upload your own voice (auto-transcribed automatically) → press Play to bring the bot into the room.
- `/talk` — speak with the character (push-to-talk: records audio for `TALK_RECORD_SECONDS` seconds after the command).
- `/interrupt on|off` — toggle the ⏹️ button that cancels a pending generation during `/talk` (this is not full barge-in — interrupting while the bot is speaking is still WIP per ADR-002, but this button reduces wait time if a response is slow/unwanted, letting you cancel and start over immediately).

## Language — English is the default for now

`SPEECH_LANGUAGE=en` in `.env` — English was chosen because CPU-friendly STT/TTS models are much easier to find and faster than the Thai path.
**The Thai-side code (Typhoon Thai LLM per the original plan + translation system) has not been removed**, it's just disabled (`TYPHOON_ENABLED=false`,
`TRANSLATION_ENABLED=false`). You can switch back by setting `SPEECH_LANGUAGE=th` and changing `STT_MODEL_ID` in
`local-gpu-service/stt_server.py` back to `Thaweewat/whisper-th-small-ct2` — but you must complete Spike 2
(checking Thai audio quality via GPT-SoVITS) before using it for real. This has not been tested yet.

## What's not done yet / needs your own testing (important)

- [ ] Never actually run with real credentials — expect bugs that need fixing during testing.
- [ ] The import path for `GPT_SoVITS.TTS_infer_pack.TTS` in `gpu-service/tts_app.py` may not match the version cloned during image build — needs to be checked against the actual repo.
- [ ] `_RecordingSink` in `bot/commands/talk.py` supports one speaker at a time in a simple way (MVP) — does not yet handle multiple people speaking simultaneously in the room.
- [ ] Spike 1 (latency benchmark) and Spike 2 (Thai audio quality) from pre-development-plan.md have not been done — should be done before deploying for real for others to use.
- [ ] Barge-in (VAD/streaming) is still WIP as agreed — this codebase is purely turn-based.

## Reference

See `docs/discord-voice-ai-architecture.md` and `docs/pre-development-plan.md` for the full context behind all decisions (ADRs, cost estimates, deploy checklist).
