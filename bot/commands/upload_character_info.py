"""
/upload_character_info — provide character data (lore/personality) + an original voice
sample, for characters that don't have a Wikipedia page or a Fandom wiki (e.g. characters
from a small YouTube video, or your own OC).

As requested: both of these are required together in the one command:
  1) Character data (text or a .txt file, at least one — you can provide both, they'll be
     concatenated). No character-count limit is imposed on our side — only Discord's own
     limits apply (string option max 6000 characters / Discord's own file attachment size limit).
  2) The character's original voice file (voice) — recommended 3-10s, clear audio (longer/
     shorter will show a warning but won't block the upload, since only GPT-SoVITS actually
     enforces the 3-10s range at synthesis time; if using Piper (fixed-voice), the voice file
     won't be used for cloning anyway).

Why require both: if you only provide character data, the bot won't have a voice to speak as
that character (it'll fall back to the system's default voice). Users have hit this issue
before — requiring both together from the start means you don't have to guess that you need
to separately call /upload_voice afterward.

Why this has to be a slash command instead of a plain modal: Discord caps modal TextInput at
4000 characters (can't be changed in our code) and modals can't accept file attachments at
all. The "Character data (optional)" field in the search modal (bot/commands/panel.py) only
supports short text with no voice because of this. This command is the full-featured
alternative for niche characters that need both long-form data and a voice.

Automatically finds the room to index into from the voice channel the user calling the
command is currently in — no need to type a room id.
"""
from __future__ import annotations

import logging

import discord
from discord import app_commands

from bot.clients.character_fetcher import index_character_from_text
from bot.commands.upload_voice import save_reference_voice
from bot.memory.room import room_store

logger = logging.getLogger(__name__)


def register(tree: app_commands.CommandTree):
    @tree.command(
        name="upload_character_info",
        description="Add character data (text/.txt) + voice sample (3-10s) for characters without a wiki page",
    )
    @app_commands.describe(
        name="Character name",
        voice="The character's original voice file (.wav/.mp3), recommended 3-10s, clear audio — required",
        text="Type/paste the character's lore-personality directly (max 6000 characters per Discord's limit)",
        file="Or attach a .txt file instead/in addition (no limit from us, only Discord's file size limit)",
        transcript="(optional) .txt matching the voice's text — skips auto-STT and uses this text instead",
    )
    async def upload_character_info_cmd(
        interaction: discord.Interaction,
        name: str,
        voice: discord.Attachment,
        text: str | None = None,
        file: discord.Attachment | None = None,
        transcript: discord.Attachment | None = None,
    ):
        if not text and file is None:
            await interaction.response.send_message(
                "You need to provide at least one of: type text in `text`, or attach a `.txt` file in `file` "
                "(in addition to the voice file in `voice`, which is already required)",
                ephemeral=True,
            )
            return

        room = room_store.get_by_user_voice(interaction.user)
        if room is None:
            await interaction.response.send_message(
                "You need to be in a voice channel with an open Session before you can add character data "
                "(click 🎬 Start New Session in the Main Bot UI panel first)",
                ephemeral=True,
            )
            return

        if file is not None and not file.filename.lower().endswith(".txt"):
            await interaction.response.send_message(
                "Only `.txt` files are supported for character data (plain text, not .docx/.pdf)", ephemeral=True
            )
            return

        await interaction.response.defer(thinking=True)

        parts: list[str] = []
        if text and text.strip():
            parts.append(text.strip())

        if file is not None:
            try:
                raw = await file.read()
                file_text = raw.decode("utf-8", errors="ignore").strip()
                if file_text:
                    parts.append(file_text)
            except Exception:
                logger.exception("Failed to read the attached character data file")
                await interaction.followup.send(
                    "❌ Failed to read the file — try saving it as UTF-8 .txt and re-uploading", ephemeral=True
                )
                return

        # No longer truncating content length ourselves (previously capped at 15,000
        # characters) — only Discord's own limits (6000-character string option / attachment
        # file size) apply now.
        combined = "\n\n".join(parts).strip()
        if not combined:
            await interaction.followup.send("❌ No text to index (text is empty and the file is empty too)", ephemeral=True)
            return

        try:
            match = await index_character_from_text(name, combined)
        except Exception:
            logger.exception("Failed to index character data (name=%r)", name)
            match = None

        if match is None:
            await interaction.followup.send("❌ Failed to index character data, try again", ephemeral=True)
            return

        room.character_id = match["character_id"]
        room.character_name = match["name"]
        room.character_detail = match["personality_summary"]

        # Use the same character_id that was just used to index the character data, so the
        # voice and the lore chunks live in the same namespace (reuses the same helper as
        # /upload_voice to avoid duplicated code / diverging behavior).
        try:
            ref_text, duration_warning = await save_reference_voice(match["character_id"], voice, transcript)
            room.custom_reference_audio = True
        except Exception:
            logger.exception("Failed to save the original voice file (character_id=%s)", match["character_id"])
            ref_text, duration_warning = "", "\n⚠️ Failed to save the voice file — this character will use the system's default voice for now, try /upload_voice again"
            room.custom_reference_audio = False

        await interaction.followup.send(
            f"✅ Indexed data for **{match['name']}** (with original voice)\n"
            f"Personality summary: {match['personality_summary']}\n"
            f"Reference voice (reference text: \"{ref_text or '(empty)'}\"){duration_warning}\n\n"
            "Takes effect for this room starting with the next message (click 📝 Text Mode or ▶️ Voice Mode to start chatting)"
        )
