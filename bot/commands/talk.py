"""
Low-level voice helper — STT -> LLM (with session memory) -> TTS -> play back in the voice room

No slash command lives in this file anymore (per the agreement: regular users only use
buttons in the Main Bot UI panel, see bot/commands/panel.py). This file just holds the
functions/classes that panel.py calls when Play/Pause is pressed:
_generate_and_play / _run_turn / _listen_cycle / _listen_loop / _CancelView / _RecordingSink

Accepts "session" as an object with the same interface as bot/memory/room.py::RoomSession
(add_turn, build_prompt_messages, character_name, character_id, interrupt_enabled,
listening_active, _active_task) — so these functions can be reused without being tied
directly to RoomSession.

Uses discord-ext-voice-recv to receive audio, since standard discord.py can't receive audio
(pip install discord-ext-voice-recv)

Scope note: this isn't real VAD yet (ADR-002) — "continuous listening" is simulated by
recording in fixed-length windows (TALK_RECORD_SECONDS per cycle) instead.
"""
from __future__ import annotations

import array
import asyncio
import io
import logging
import os
import tempfile
import wave

import discord
from discord.ext import voice_recv

from bot.clients.llm_client import llm_client
from bot.clients.modal_client import synthesize_speech, transcribe_audio
from bot.clients.vectorize_client import find_lore_chunks
from bot.commands.character import build_character_system_prompt
from bot.config import config

logger = logging.getLogger(__name__)


def _normalize_pcm(pcm: bytes, *, target_peak: float = 0.9, max_gain: float = 12.0) -> bytes:
    """Auto-gain: automatically boosts the volume if the mic input is quiet (peak
    normalization applied after recording finishes, not real-time AGC). This helps
    faster-whisper "hear" much more clearly, because if the audio is too quiet, STT
    often returns empty text (as if it heard nothing at all). Can't use the old audioop
    module here since it was removed from the stdlib as of Python 3.13, so this is
    implemented by hand with array (no numpy dependency needed).
    """
    samples = array.array("h")
    samples.frombytes(pcm)
    if not samples:
        return pcm

    peak = max(abs(s) for s in samples)
    if peak == 0:
        return pcm  # dead silence, nothing to amplify (mic muted / no one spoke)

    scale = min((32767 * target_peak) / peak, max_gain)
    if scale <= 1.05:
        return pcm  # already loud enough, no need to boost further

    for i in range(len(samples)):
        v = int(samples[i] * scale)
        samples[i] = 32767 if v > 32767 else (-32768 if v < -32768 else v)

    logger.info("Auto-gain: boosted input audio x%.1f (original peak %d)", scale, peak)
    return samples.tobytes()


class _RecordingSink(voice_recv.AudioSink):
    """Buffers PCM per speaker, so multiple people speaking in the same room during one
    recording window are all captured."""

    def __init__(self):
        super().__init__()
        self._buffers: dict[int, bytearray] = {}

    def wants_opus(self) -> bool:
        return False

    def write(self, user, data: voice_recv.VoiceData):
        if user is None:
            return
        buf = self._buffers.setdefault(user.id, bytearray())
        buf.extend(data.pcm)

    def cleanup(self):
        pass

    def buffered_user_ids(self) -> list[int]:
        """user_id for everyone who has recorded audio this cycle (non-empty buffer)"""
        return [uid for uid, buf in self._buffers.items() if buf]

    def pcm_to_wav_bytes(self, user_id: int, *, sample_rate: int = 48000, channels: int = 2) -> bytes | None:
        pcm = self._buffers.get(user_id)
        if not pcm:
            return None
        pcm = _normalize_pcm(bytes(pcm))
        out = io.BytesIO()
        with wave.open(out, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(sample_rate)
            wf.writeframes(pcm)
        return out.getvalue()


class _CancelView(discord.ui.View):
    """The cancel button for an in-progress generation — appears whenever
    session.interrupt_enabled=True (the default). Not full barge-in support yet
    (still WIP per ADR-002), but it cuts down wait time: if the reply looks like it's
    heading somewhere wrong, cancel it and speak again immediately without waiting for
    the current generation to finish.
    """

    def __init__(self, task: asyncio.Task):
        super().__init__(timeout=120)
        self._task = task

    @discord.ui.button(label="⏹️ Cancel", style=discord.ButtonStyle.danger)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not self._task.done():
            self._task.cancel()
        await interaction.response.send_message("Cancelled", ephemeral=True)


async def _generate_and_play(session, vc, user_text: str, thinking_msg: discord.Message) -> None:
    """Split out into its own task so it can be cancelled from the button (see _CancelView)"""
    # Old bug: session.character_id (e.g. "jax") was accidentally being passed in as the
    # personality_summary, so the AI had no character context beyond a bare name — must pass
    # character_detail instead (the actual personality_summary text produced by the
    # data-pipeline search/embedding step).
    system_prompt = build_character_system_prompt(session.character_name, session.character_detail)

    # Retrieve-per-turn RAG: fetch the lore chunks most relevant to this specific question
    # and append them to the system prompt (instead of one fixed summary blob for the whole
    # session). Only characters that came from fetch-on-demand (bot/clients/character_fetcher.py)
    # have these chunks stored — characters prepared manually the old way will just get an
    # empty list, which is harmless (silently skipped).
    try:
        lore_chunks = await find_lore_chunks(session.character_id, user_text, top_k=3)
        if lore_chunks:
            system_prompt += "\n\nInformation specifically relevant to this question:\n" + "\n".join(
                f"- {c}" for c in lore_chunks
            )
    except Exception:
        logger.exception("Lore retrieval failed (doesn't affect the main conversation, skipping)")

    messages = session.build_prompt_messages(system_prompt)

    reply_text = await llm_client.chat(messages)
    await session.add_turn("assistant", reply_text)
    await thinking_msg.edit(
        content=f"**You:** {user_text}\n🔊 {session.character_name} is voicing the reply...", view=None
    )

    audio_bytes = await synthesize_speech(reply_text, character_id=session.character_id)

    # Write to a real temp file instead of piping io.BytesIO into ffmpeg's stdin (pipe=True).
    # Old approach: FFmpegPCMAudio(io.BytesIO(...), pipe=True) — discord.py spawns a background
    # thread that reads from the BytesIO in chunks and writes them into ffmpeg's stdin pipe.
    # This is a known source of intermittent early cutoffs in discord.py + ffmpeg setups
    # (reported as only part of a reply being audible, especially on Windows) due to
    # buffering/thread-timing interactions between that writer thread and ffmpeg's own
    # stdin-reading loop. Writing the complete audio to disk first and having ffmpeg open it
    # as a real file removes that whole class of pipe-timing issue — ffmpeg reads a fully
    # written, complete file rather than racing a live writer thread.
    #
    # executable=config.ffmpeg_path instead of relying on plain "ffmpeg" (which depends on
    # PATH), because PATH entries just added via winget often aren't visible to processes
    # that were already running, or ones launched from an old shortcut. Setting an absolute
    # path directly in .env (FFMPEG_PATH) fixes this permanently without needing to open a
    # fresh terminal every time.
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(audio_bytes)
    tmp.close()

    # Bug fixed here: playback runs on a background thread inside discord.py's voice player,
    # so if ffmpeg fails AFTER vc.play() has already returned (e.g. it can't decode the file,
    # or gets killed), the only place that error used to show up was logger.exception() in the
    # server's own terminal — the Discord message below always got edited to show the full text
    # reply regardless, so from the user's side it looked like "the AI replied" with silent,
    # unexplained missing audio every time this happened. Capturing the running loop here lets
    # the after= callback (which runs off-loop) safely post a real error back into the channel
    # via asyncio.run_coroutine_threadsafe, so playback failures are never silent again.
    loop = asyncio.get_running_loop()

    def _cleanup_tmp(error: Exception | None) -> None:
        if error:
            logger.exception("Playback error", exc_info=error)
            asyncio.run_coroutine_threadsafe(
                thinking_msg.channel.send(
                    f"⚠️ {session.character_name}'s voice failed to play (ffmpeg/audio error) — "
                    f"the reply text above is correct, but no audio was produced. "
                    f"Check the bot's terminal log for the full traceback."
                ),
                loop,
            )
        try:
            os.remove(tmp.name)
        except OSError:
            pass  # already removed, or Windows still holding a handle briefly — harmless either way

    # Bug fixed here too: if a previous turn's audio was still playing when a new turn starts
    # (e.g. two people spoke in the same listen cycle, or a reply came back slower than usual),
    # vc.play() raises discord.ClientException("Already playing audio.") — which used to abort
    # the whole turn with a generic "⚠️ An error occurred while generating the reply" and no
    # audio at all. Stopping any in-flight playback first makes back-to-back turns reliable
    # instead of silently failing whenever they overlap.
    if vc.is_playing() or vc.is_paused():
        vc.stop()

    try:
        source = discord.FFmpegPCMAudio(tmp.name, executable=config.ffmpeg_path)
        vc.play(source, after=_cleanup_tmp)
    except Exception:
        logger.exception("Failed to start voice playback (character_id=%s)", session.character_id)
        try:
            os.remove(tmp.name)
        except OSError:
            pass
        await thinking_msg.edit(
            content=(
                f"**You:** {user_text}\n**{session.character_name}:** {reply_text}\n"
                "⚠️ Voice playback could not start (ffmpeg error) — see the bot's terminal log."
            ),
            view=None,
        )
        return

    await thinking_msg.edit(content=f"**You:** {user_text}\n**{session.character_name}:** {reply_text}", view=None)


async def _run_turn(session, vc, user_text: str, channel: discord.abc.Messageable) -> None:
    """One full conversation turn (STT already done) — sends a thinking indicator, creates a
    cancellable task, and waits until it finishes or is cancelled via the _CancelView button
    (if interrupt is enabled).
    """
    await session.add_turn("user", user_text)
    thinking_msg = await channel.send(f"**You:** {user_text}\n🤔 {session.character_name} is thinking...")

    task = asyncio.create_task(_generate_and_play(session, vc, user_text, thinking_msg))
    session._active_task = task

    if session.interrupt_enabled:
        await thinking_msg.edit(view=_CancelView(task))

    try:
        await task
    except asyncio.CancelledError:
        await thinking_msg.edit(content=f"**You:** {user_text}\n⏹️ Cancelled", view=None)
    except Exception:
        logger.exception("Generation failed")
        await thinking_msg.edit(
            content=f"**You:** {user_text}\n⚠️ An error occurred while generating the reply", view=None
        )


async def _listen_cycle(vc, session, channel: discord.abc.Messageable) -> None:
    """One listening cycle (TALK_RECORD_SECONDS long) — processes everyone who spoke during
    that window, one at a time."""
    sink = _RecordingSink()
    vc.listen(sink)
    await asyncio.sleep(config.talk_record_seconds)
    vc.stop_listening()

    user_ids = sink.buffered_user_ids()
    if not user_ids:
        # No audio came in at all this cycle — the most common cause: the bot is
        # server-deafened (check for the crossed-out headphones icon next to the bot's
        # name in the voice room) or no one actually spoke during this window.
        logger.info("Listen cycle: no audio came in at all (0 users) — check whether the bot is deafened")
        return

    for user_id in user_ids:
        raw_len = len(sink._buffers.get(user_id, b""))
        wav_bytes = sink.pcm_to_wav_bytes(user_id)
        if not wav_bytes:
            continue
        logger.info("Listen cycle: user_id=%s recorded %d raw PCM bytes", user_id, raw_len)
        try:
            user_text = await transcribe_audio(wav_bytes)
        except Exception:
            logger.exception("STT failed (listen loop)")
            continue
        logger.info("Listen cycle: STT result = %r", user_text)
        if not user_text:
            continue
        await _run_turn(session, vc, user_text, channel)


async def _listen_loop(session, channel: discord.abc.Messageable, vc) -> None:
    """Continuous listening loop — started/stopped from the ▶️ Play / ⏸️ Pause buttons in
    RoomControlView (panel.py). Not real VAD yet (still WIP per ADR-002); simulated with
    back-to-back fixed-length recording windows instead.
    """
    try:
        while session.listening_active:
            await _listen_cycle(vc, session, channel)
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.exception("Listen loop crashed")
    finally:
        session.listening_active = False
