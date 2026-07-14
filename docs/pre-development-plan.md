# Pre-Development Plan — Discord Voice AI Bot

**Reference:** `discord-voice-ai-architecture.md` (ADR / System Design / Deploy Checklist)
**Goal of this file:** What needs to be prepared/decided/tested **before** starting to write actual Phase 1 code.

---

## 1. Accounts & Credentials to Sign Up For / Enable

- [ ] Discord Developer Portal — create a Bot Application, enable Privileged Intents (Voice, Message Content).
- [ ] Google AI Studio / Gemini API — request an API key, check the rate limit for the tier being used.
- [ ] Modal account — link billing, set a spending limit/alert from day one.
- [ ] Cloudflare account — enable Workers AI, Vectorize, KV (must be on a paid plan to use Vectorize).
- [ ] Fly.io account — confirm the account isn't tied to legacy GPU config that will break after Aug 1.
- [ ] (Phase 2) Hugging Face account — for downloading a DeepSeek R1 distilled checkpoint or base model for finetuning.

## 2. Environment Setup (Local Dev)

- [ ] Python 3.10+ with separate virtualenvs for (a) bot logic (lightweight) and (b) GPU service code to be deployed to Modal (heavy, has torch/CUDA deps).
- [ ] Install `discord.py` (or `nextcord`/`hikari` if a more flexible voice-receive implementation is needed — check which fork is still actively maintained).
- [ ] Clone `RVC-Boss/GPT-SoVITS` and test running it locally first (even without a powerful GPU, run through the pipeline once to understand the input/output format).
- [ ] Clone `biodatlab/thonburian-whisper` and test transcribing sample Thai audio.
- [ ] Install the Modal CLI (`pip install modal`) + `modal setup` to link to an account.
- [ ] Install `wrangler` (Cloudflare CLI) for managing Vectorize/KV/Workers AI.

## 3. Data Preparation

- [ ] Write a scraper to pull character data from the desired fandom.com pages (name, personality, notable quotes, summary) — clearly define scope for how many series/characters to scrape at the start; don't build an unbounded crawler.
- [ ] Convert character data into embeddings and load them into Cloudflare Vectorize.
- [ ] Find/prepare reference audio files for the characters to be used with GPT-SoVITS — check usage rights for each file (personal use only).
- [ ] Prepare a prompt template for the "semantic search → summarize into prompt" step in a consistent format; test with 2-3 characters before expanding.

## 4. Legal / Scope Guardrails (must be agreed upon clearly before starting)

- [ ] Confirm the usage scope: private Discord server only, do not distribute generated audio outside the server.
- [ ] No commercial use of any kind (consistent with the XTTS/CPML license and to avoid character copyright issues).
- [ ] Write a short disclaimer in the bot's footer/README stating this is a personal experimental project.

## 5. Technical Spikes to Complete Before Building the Full System

Goal: validate key assumptions before spending time building the full pipeline.

- [ ] **Spike 1 — Latency benchmark**: measure the real round-trip time of Whisper (STT) + GPT-SoVITS (TTS) on Modal as separate endpoints, to see the combined total in seconds, before deciding on keep_warm.
- [ ] **Spike 2 — Thai audio quality via GPT-SoVITS**: test how natural GPT-SoVITS sounds when producing Thai speech (this model wasn't built specifically for Thai). If the audio isn't smooth, consider a fallback or mixing English/Thai audio.
- [ ] **Spike 3 — Concurrent session test**: simulate 2-3 sessions hitting the Modal endpoint simultaneously, check whether autoscaling actually works as expected and whether the resulting real cost matches the estimate.
- [ ] **Spike 4 — Session memory summarization**: test the summarization prompt every 5 turns to see if it retains enough key information without losing the character's personality.

## 6. Repo / Project Structure (proposed layout)

```
discord-voice-ai-bot/
├── bot/                    # runs on Fly.io
│   ├── main.py
│   ├── commands/           # change voice, select character, etc.
│   ├── memory/             # session state + summarization logic
│   └── clients/            # calls Modal, Gemini, Vectorize
├── gpu-service/            # deployed to Modal
│   ├── stt_app.py          # Thonburian Whisper endpoint
│   └── tts_app.py          # GPT-SoVITS endpoint
├── data-pipeline/
│   ├── scraper.py          # pulls data from fandom.com
│   └── embed_and_index.py  # pushes into Cloudflare Vectorize
└── docs/
    ├── discord-voice-ai-architecture.md
    └── pre-development-plan.md
```

## 7. Definition of Done — Phase 1 MVP

Phase 1 is considered functional when:

- [ ] A character can be selected via a command, and the system correctly pulls the data + configures the voice.
- [ ] Speaking in a voice room results in a response in that character's voice within acceptable latency (per the threshold referenced in the deploy checklist).
- [ ] The conversation is remembered continuously across at least 20 turns without losing context.
- [ ] Getting kicked from the room produces a `.txt` file summarizing the memory.
- [ ] Monthly cost stays within the estimated budget (see the table in the architecture doc).
