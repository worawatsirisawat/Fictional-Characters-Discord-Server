# Discord Voice AI Bot — Architecture & Deployment Plan

**Project:** A Discord bot that transforms into a character voice and can hold interactive conversations via Generative AI (private server only).
**Status:** Phase 1 (Hack Club AI Proxy, turn-based) is being designed. Barge-in/VAD is on hold as WIP. Phase 2 (Finetuned) is planned in advance.

---

## ADR-001: GPU Inference Hosting for the STT/TTS Pipeline

**Status:** Proposed
**Deciders:** Project owner

### Context

Fly.io announced it is discontinuing GPU service after August 1, 2026 (all tiers — A10, L40S, A100), which means a new provider is needed to run GPT-SoVITS (TTS) and Thonburian Whisper (STT). The requirement is that it must support multiple concurrent sessions and consistently low latency — not just "cheapest with a cold start every time."

### Decision

**Use Modal as the primary GPU inference layer** (running Whisper + GPT-SoVITS).

### Options Considered

| | RunPod Serverless | Modal | Fly.io GPU (previous) |
|---|---|---|---|
| L4 price | ~$0.84/hr (per-second billing) | ~$0.80/hr (per-second billing) | Discontinued Aug 1, 2026 |
| Cold start | 6–12 sec (large container), <200ms with FlashBoot on a small container | Similar, `min_containers`/keep-warm controllable directly in code | N/A |
| Warm pool control | Available but configured through a queue system | Easier to control via a Python decorator (`@app.cls(keep_warm=1)`) | N/A |
| Best suited for | Batch/queue-style workloads | Real-time workloads that need precise warm container control | Ruled out |

**Reasons for choosing Modal:**
1. Warm/cold control lives directly in the same Python code that already wraps GPT-SoVITS/Whisper — no need to learn a separate queue system.
2. Per-second billing + true scale-to-zero — you only pay while people are actually talking.
3. Supports multiple concurrent sessions via container autoscaling under load.

### Trade-off Analysis

You have to pay for warm containers in advance if you want consistent latency (not letting it scale-to-zero all the time) — this is a direct cost vs. latency decision point. It's recommended to keep_warm only during the hours the server is actually active.

### Consequences

- Locked into the Modal SDK (Python) instead of the previous Fly.io GPU.
- Requires a separate deploy script from the main bot (bot lives on Fly.io, GPU service lives on Modal).
- One more external dependency to monitor.

### Action Items

1. [ ] Set up a Modal account + deploy GPT-SoVITS as an endpoint.
2. [ ] Set up a Modal endpoint for Thonburian Whisper.
3. [ ] Test real warm/cold latency before wiring it into the bot.
4. [ ] Set a budget alert on Modal.

---

## ADR-002: LLM Provider + Barge-in (Interrupting Speech) Capability

**Status:** Proposed
**Deciders:** Project owner

### Context

A free API key was obtained from **Hack Club AI Proxy** (`ai.hackclub.com/proxy/v1`, OpenAI-compatible, gives access to Gemini/GPT-5.2/Kimi K2/Qwen3, etc. under a single key, no cost). Additionally, the bot should support being "interrupted" while it's speaking (barge-in), which the previous turn-based architecture (wait for a full sentence to finish before listening again) does not support.

### Decision

1. **Replace "Gemini API" with "Hack Club AI Proxy"** as the primary LLM endpoint for Phase 1 (Gemini can still be called through this proxy if desired) — this brings LLM cost down to $0, but requires an **abstraction layer** in the code (a central interface not tied to a single provider) in case the key gets revoked/rate-limited in the future.
2. **VAD + Streaming pipeline + Interrupt state machine (barge-in) → put on hold as WIP.** Not implemented in the first round of Phase 1 due to high complexity (Discord voice-receive is not yet mature, Thai sentence-boundary detection needs tuning, a working cancel chain is required). **The first round of Phase 1 uses the existing turn-based approach** (wait for the user to finish speaking → STT → LLM → TTS → play to completion), and barge-in will be revisited as an enhancement later once the core pipeline is stable.

### Trade-off Analysis

- Hack Club Proxy is free but has no SLA — suitable as the primary provider for a personal/private-server project like this, but should not be hard-coded permanently.
- Barge-in requires shifting from a batch pipeline (wait for the full response before playing audio) to a fully streaming one (LLM token stream → TTS sentence-chunk stream), which increases orchestration complexity but makes the conversation feel much more fluid and "real," matching the project's goal.
- Pending requests (LLM + TTS) need to be genuinely cancellable at the request level — if the provider doesn't support stream cancellation, cost may be wasted on generation that gets discarded whenever an interrupt happens frequently.

### Consequences

- The bot process (Fly.io) needs to run continuous VAD on the incoming audio stream (slightly increases CPU load but doesn't require a GPU).
- Need to choose a TTS mode that supports streaming (GPT-SoVITS streaming mode, or consider adding CosyVoice 2 for use cases that need especially low latency).
- Adds new states to the system: `IDLE → LISTENING → THINKING → SPEAKING → INTERRUPTED`.

### Action Items

1. [ ] Write an LLM client abstraction (a single interface that can swap providers: Hack Club Proxy / Gemini directly / others).
2. [ ] Test Hack Club Proxy for real (rate limits, stability, latency) before wiring it into the system.
3. [ ] Choose a VAD library (e.g. Silero VAD, webrtcvad) and test the false-positive rate against Discord background noise.
4. [ ] Implement cancel/abort on the Modal endpoint (genuinely stop generation mid-flight).
5. [ ] Test end-to-end barge-in: interrupt mid-sentence while the bot is speaking, and measure how quickly the bot's audio actually stops.

---

## System Design: End-to-End Pipeline

### Requirements

**Functional:** Select a character voice (semantic search), converse by voice in a turn-based manner (speak → wait for the bot to finish responding → speak again), remember the conversation within a session, send a memory file before leaving the room.

**Non-functional:** Support multiple concurrent sessions, consistently low latency, lowest achievable cost (LLM = $0 via Hack Club Proxy), primarily supports the Thai language.

**Constraint:** Fly.io no longer has GPU, so compute-heavy workloads must be split off to a different host | Hack Club Proxy has no guaranteed SLA.

**Scope note:** Barge-in (interrupting speech) is intentionally on hold as WIP — the first round of Phase 1 uses standard turn-based interaction first to reduce complexity while getting started, and VAD/streaming will be added later once the core pipeline is stable (see the "Future Enhancement" section at the end of this document).

### Component Diagram — Phase 1 (turn-based, what actually exists now)

```
Discord Voice Channel
        │  (audio stream, waits until the user finishes speaking)
        ▼
┌─────────────────────────┐
│  Bot Process (Fly.io)   │  shared-cpu-1x, always-on, ~$2-10/mo
│  - Discord Gateway conn │
│  - Session state (RAM)  │
│  - Orchestration logic  │
└─────────┬────────────────┘
          │ audio chunk (gRPC/HTTPS)
          ▼
┌─────────────────────────┐
│  Modal GPU Service (L4) │  Thonburian Whisper → text
│  keep_warm=1 during     │
│  active hours           │
└─────────┬────────────────┘
          │ text
          ▼
┌──────────────────────────┐      ┌──────────────────────────┐
│  Hack Club AI Proxy       │◄────►│ Cloudflare Vectorize      │
│  (ai.hackclub.com, free)  │      │ (character embeddings     │
│  qwen3-32b / Gemini etc.  │      │  from fandom.com scrape)  │
│  + session memory fetch   │      └──────────────────────────┘
└─────────┬───────────────── ┘
          │ response text (waits for the full response)
          ▼
┌─────────────────────────┐
│  Modal GPU Service (L4) │  GPT-SoVITS → character voice
│  same container/warm pool│
└─────────┬────────────────┘
          │ audio
          ▼
Discord Voice Channel (reply, plays to completion before listening again)

[Every 5 turns] → summarize → store in memory store (Fly.io volume or Cloudflare KV)
[Before being kicked] → dump summary as .txt → send in channel/DM
```

### Future Enhancement (WIP — not done in the first round of Phase 1): Barge-in

Once the turn-based pipeline is running stably, add VAD (Silero VAD) + streaming LLM→TTS + an interrupt state machine (`IDLE→LISTENING→THINKING→SPEAKING→INTERRUPTED`) as detailed in ADR-002 — the decision and trade-off analysis are kept in ADR-002 as a reference for when this work resumes, so it doesn't need to be re-thought from scratch at that time.

### Phase 2 (future — Finetuned Model)

The one thing that changes: the "Hack Club AI Proxy" box gets replaced/augmented by a **Finetuned model (LoRA) on Cloudflare Workers AI** — Hack Club Proxy (and Gemini called through it) is reduced to just data collection (storing training logs) + fallback for when the smaller model can't answer. The VAD/streaming/interrupt state machine keeps the same structure, unchanged.

**Important to note:** Cloudflare Workers AI LoRA only supports text models (Mistral/Gemma/Llama2), it does not support voice models like GPT-SoVITS. So the voice component must always remain on Modal/GPU regardless of phase — Cloudflare only replaces the "thinking brain" (LLM) part.

### Memory Data Flow

Session memory is stored as a rolling summary (every 5 turns, summarize and overwrite the old one) in the bot process's RAM during the session, synced to Cloudflare KV as a checkpoint in case the bot restarts, and dumped as a `.txt` file when the session ends.

### Scaling

Increased load → Modal auto-spawns new containers (each session can get its own container) → cost scales with actual usage, no need to pay upfront for renting a GPU for a whole month.

### Monthly Cost Estimate

(Assuming ~6 hrs/day of average real usage with people talking)

| Item | Estimate |
|---|---|
| Fly.io bot (always-on) | $2–10 |
| Modal GPU (L4, warm 6 hrs/day) | ~$0.80 × 6 × 30 ≈ $144 |
| Cloudflare Vectorize (small embeddings) | < $1 |
| Cloudflare Workers AI (Phase 2, LoRA) | $0.011/1,000 neurons — minor if traffic isn't high |
| Hack Club AI Proxy (LLM, Phase 1) | **$0** — no guaranteed SLA, should have a backup fallback provider |

**Note:** The single biggest remaining cost is Modal GPU (the STT/TTS layer), since the LLM layer is now free thanks to Hack Club Proxy.

**Additional cost-cutting opportunity:** Set `keep_warm` only during hours when server members are actually active (e.g. evening–late night) rather than warm 24 hours a day. If you accept a 6-12 sec cold start at the beginning of each period, Modal costs can be cut by more than half.

---

## Deploy Checklist: Discord Voice AI Bot (Phase 1)

**Deployer:** _______________ **Date:** _______________

### Pre-Deploy

- [ ] All secrets set: Discord bot token, Hack Club AI Proxy API key, Modal endpoint token, Cloudflare Vectorize API key.
- [ ] Test the Modal endpoint separately from the bot (send audio directly to Whisper/GPT-SoVITS first, check real latency).
- [ ] Vectorize index already has character data ready (scraping from fandom.com done + embedded).
- [ ] Test that summarization every 5 turns works correctly and doesn't lose context.
- [ ] Test the full "kicked → sends .txt file" flow.
- [ ] ~~Test barge-in~~ (WIP — not included in the first round of Phase 1 scope, see "Future Enhancement").
- [ ] Set a budget alert on Modal (Hack Club Proxy is free but should have a backup fallback LLM provider in case the key has issues).
- [ ] Have a rollback plan: keep the previous Fly.io release available for immediate redeploy.

### Deploy

- [ ] Run `modal deploy` for the GPU service first, then `fly deploy` for the bot (to prevent the bot from connecting to an endpoint that isn't ready yet).
- [ ] Smoke test: join a voice room → select a character → speak → wait for the voice response, measure real end-to-end latency.
- [ ] Test 2-3 concurrent sessions (simulate concurrent users) and check whether Modal scales up in time.
- [ ] Monitor error rate/latency for the first 15 minutes after deploy.

### Post-Deploy

- [ ] Check the Modal dashboard to make sure no container is stuck warm with no one using it (cost leak).
- [ ] Check the memory summarization logs for any accumulating errors.
- [ ] Let server members know the bot is ready to use.

### Rollback Triggers

- End-to-end latency (speak → hear the response) consistently exceeds 5–6 seconds.
- Modal cost exceeds the set daily budget / Hack Club Proxy stops responding (immediate fallback required).
- Character voice glitches/mismatches too often (Vectorize match errors).

---

## Reference — Tech Stack Summary

| Layer | Technology | Notes |
|---|---|---|
| Bot orchestration | Fly.io (shared-cpu-1x) | No GPU needed |
| VAD (Voice Activity Detection) | Silero VAD / webrtcvad (WIP, not yet implemented) | Reserved for barge-in in a future enhancement |
| STT | Thonburian Whisper (on Modal) | Fine-tuned specifically for Thai |
|
