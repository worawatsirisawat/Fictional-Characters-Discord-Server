"""
/upload_voice — the one remaining slash command for regular users (besides the buttons in
the Main Bot UI), because Discord doesn't support attaching files through a button/modal
directly — a slash command with an Attachment option is required (see the explanation in the
"📎 Upload Session" button in bot/commands/panel.py)

Automatically finds the room to upload the voice to from the voice channel the user calling
the command is currently in — no need to type a room id.

transcript (optional): you can also attach a .txt file with text matching the reference
audio. If attached, that file's text is used instead of running automatic STT (more accurate,
since STT can mistranscribe, especially for short clips or accented speech). If not attached,
it still works the same as before — auto-transcribing.
"""
from __future__ import annotations

import asyncio
import logging
import os
import wave

import discord
from discord import app_commands

from bot.clients.modal_client import transcribe_audio
from bot.config import config
from bot.memory.room import room_store

logger = logging.getLogger(__name__)


async def _normalize_to_wav(path: str) -> str:
    """Re-encodes whatever was just saved at `path` into a real 16-bit PCM WAV, in place.

    Bug this fixes: file.save() below writes the uploaded attachment's raw bytes verbatim into
    a file that's always named reference.wav, no matter what format the original file actually
    was. Both this command's own description and /upload_character_info's advertise ".wav/.mp3"
    as accepted — but an uploaded .mp3 saved that way produces a file that's genuinely
    MP3-encoded data sitting inside a file called "reference.wav". soundfile.read() in
    stt_server.py (and GPT-SoVITS's own audio loading) can't decode that, which surfaced as a
    500 Internal Server Error from the STT server with no useful message on the bot side.

    ffmpeg (already a hard dependency of this project — see config.ffmpeg_path, used for Discord
    voice playback) can decode basically any common audio format regardless of its extension, so
    running every upload through it once guarantees a real, valid WAV file downstream no matter
    what the user actually uploaded. Returns an empty string on success, or an error message
    string if ffmpeg itself failed (e.g. a genuinely corrupt/empty file) — in that failure case
    the original raw file is left in place as a best-effort fallback rather than deleted.

    Deliberately does NOT force the sample rate down to 16kHz (an earlier version of this fix
    did, which caused a real regression: GPT-SoVITS voice cloning quality degraded badly on
    16kHz/telephone-quality reference audio, producing warped, inconsistent-sounding output —
    reported as the voice randomly "switching tones" mid-sentence). faster-whisper (STT) already
    resamples internally to whatever rate it needs regardless of the input, so there was never
    an actual reason to downsample for STT's sake — only the container/codec needed fixing (any
    format -> a real PCM WAV), not the audio quality itself. -ar is intentionally omitted here so
    ffmpeg keeps the source's original sample rate.
    """
    tmp_path = path + ".normalized.wav"
    proc = await asyncio.create_subprocess_exec(
        config.ffmpeg_path, "-y", "-i", path, "-ac", "1", "-sample_fmt", "s16", tmp_path,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()

    if proc.returncode != 0 or not os.path.exists(tmp_path):
        err = stderr.decode(errors="ignore").strip().splitlines()[-1] if stderr else "unknown ffmpeg error"
        logger.warning(
            "Failed to normalize uploaded audio to WAV via ffmpeg (path=%s) — leaving the raw "
            "uploaded file as-is, transcription/synthesis may fail if it wasn't already a valid "
            "audio file. ffmpeg error: %s",
            path, err,
        )
        return f"could not process this audio file (ffmpeg: {err})"

    os.replace(tmp_path, path)
    return ""


def check_wav_duration_warning(path: str) -> str:
    """Roughly checks the audio file's duration (.wav only — other formats like .mp3 are
    silently skipped, since the wave module can only read .wav). Returns a warning message
    if it's too long/short, without blocking the upload, because GPT-SoVITS does a proper
    check again at synthesize time (with a clear error if it's too long/short). This warning
    is just an early heads-up so you don't have to wait to hit the error during an actual
    conversation.
    """
    try:
        with wave.open(path, "rb") as wf:
            duration = wf.getnframes() / wf.getframerate()
    except Exception:
        return ""  # not a .wav, or couldn't be read — skip the warning, no error

    if duration > 10.0:
        return f"\n⚠️ Audio file is {duration:.1f}s long (over 10s) — may error out during speech if using GPT-SoVITS, recommend trimming to 3-10s"
    if duration < 1.0:
        return f"\n⚠️ Audio file is very short ({duration:.1f}s) — may not be enough for good-quality voice cloning"
    return ""


async def save_reference_voice(
    character_key: str, file: discord.Attachment, transcript: discord.Attachment | None = None
) -> tuple[str, str]:
    """Saves the character's reference voice file + transcript (shared by both /upload_voice
    and /upload_character_info). Returns (ref_text, duration_warning)
    """
    voice_dir = os.path.join(config.characters_dir, f"{character_key}_voice")
    os.makedirs(voice_dir, exist_ok=True)
    ref_path = os.path.join(voice_dir, "reference.wav")
    await file.save(ref_path)

    normalize_error = await _normalize_to_wav(ref_path)
    duration_warning = f"\n⚠️ {normalize_error}" if normalize_error else check_wav_duration_warning(ref_path)

    # If the user attached their own transcript file, use that text directly instead of
    # running STT (more accurate, faster, and saves an STT server round trip) — only fall
    # back to automatic STT if nothing was attached, or reading/decoding the transcript file failed.
    ref_text = ""
    used_manual_transcript = False
    if transcript is not None:
        try:
            raw = await transcript.read()
            ref_text = raw.decode("utf-8").strip()
            used_manual_transcript = bool(ref_text)
        except Exception:
            logger.exception("Failed to read the attached transcript file — falling back to automatic STT")
            ref_text = ""

    if not used_manual_transcript:
        try:
            with open(ref_path, "rb") as f:
                ref_text = await transcribe_audio(f.read())
        except Exception:
            logger.exception("Auto-transcribe reference audio failed")
            ref_text = ""

    with open(os.path.join(voice_dir, "reference.txt"), "w", encoding="utf-8") as f:
        f.write(ref_text)

    return ref_text, duration_warning


def register(tree: app_commands.CommandTree):
    @tree.command(name="upload_voice", description="Upload your own voice file to replace the character's original voice (optional)")
    @app_commands.describe(
        file="Audio file .wav/.mp3, short, 3-10s, clear audio",
        transcript="(optional) .txt matching this audio's text — skips auto-STT and uses this text instead",
    )
    async def upload_voice_cmd(
        interaction: discord.Interaction,
        file: discord.Attachment,
        transcript: discord.Attachment | None = None,
    ):
        room = room_store.get_by_user_voice(interaction.user)
        if room is None:
            await interaction.response.send_message(
                "You need to be in a voice channel with an open Session before you can upload a voice "
                "(click 🎬 Start New Session in the Main Bot UI panel first)"
            )
            return

        await interaction.response.defer(thinking=True)

        # Reuse the room's existing character_id if it already has one (e.g. from
        # /upload_character_info or a previous search) instead of overwriting it with a new
        # custom_room_X — old bug: this used to overwrite every time even if the room already
        # had a character_id, splitting the voice and the character's lore data into two
        # different namespaces (voice ended up under custom_room_X_voice while the lore chunks
        # stayed under the original character_id).
        character_key = room.character_id or f"custom_room_{room.room_id}"

        ref_text, duration_warning = await save_reference_voice(character_key, file, transcript)

        room.character_id = character_key
        room.character_name = room.character_name or "Custom Voice"
        room.custom_reference_audio = True

        source_note = "from the attached transcript file" if transcript is not None and ref_text else "automatic transcription (STT)"
        await interaction.followup.send(
            f"✅ Now using the uploaded voice for this room (reference text {source_note}: "
            f"\"{ref_text or '(empty)'}\"){duration_warning}\n"
            "Takes effect starting with the next reply"
        )
