"""
/session command — the earlier button-driven room-creation flow:

  click "Create Room" -> creates a voice channel (with an optional user cap)
  -> search for a character (semantic search)
  -> upload your own voice (optional, auto-transcribed into reference.txt)
  -> click Play -> the bot joins the created voice channel

Every button/modal here is tied to the old SessionMemory (bot/memory/session.py), keyed
per (guild_id, user_id).

NOTE: this file is superseded by the room-based Main Bot UI panel (bot/commands/panel.py)
and is not registered in bot/main.py anymore. Kept here unused/for reference rather than deleted.
"""
from __future__ import annotations

import logging
import os

import discord
from discord import app_commands
from discord.ext import voice_recv

from bot.clients.modal_client import transcribe_audio
from bot.clients.vectorize_client import find_character
from bot.config import config
from bot.memory.session import session_store

logger = logging.getLogger(__name__)


class CreateRoomModal(discord.ui.Modal, title="Create Room"):
    room_name = discord.ui.TextInput(label="Room name", placeholder="e.g. Jax's Circus", max_length=80)
    max_users = discord.ui.TextInput(
        label="User cap (0 = unlimited)", placeholder="5", default="5", max_length=3
    )

    async def on_submit(self, interaction: discord.Interaction):
        try:
            limit = int(self.max_users.value)
        except ValueError:
            limit = 0

        guild = interaction.guild
        category = interaction.channel.category if interaction.channel else None

        # Note: catch errors explicitly and report the real reason, because if an exception
        # escapes uncaught, the Discord client just shows "Something went wrong. Try again."
        # which makes it impossible to debug what actually failed (missing bot permission,
        # rate limit, etc).
        try:
            channel = await guild.create_voice_channel(
                name=str(self.room_name.value),
                user_limit=limit if limit > 0 else None,
                category=category,
                reason=f"Created via /session ({interaction.user})",
            )
        except discord.Forbidden:
            await interaction.response.send_message(
                "❌ The bot doesn't have permission to create voice channels. Go check "
                "Server Settings > Roles > (bot's role) and enable **Manage Channels**, then try again."
            )
            return
        except discord.HTTPException as e:
            await interaction.response.send_message(f"❌ Failed to create the room: {e}")
            return

        session = session_store.get_or_create(guild.id, interaction.user.id)
        session.voice_channel_id = channel.id
        session.max_users = limit if limit > 0 else None

        await interaction.response.send_message(
            f"✅ Created room **{channel.name}** (cap: {limit or 'unlimited'})\n"
            "Next step: search for a character",
            view=SearchCharacterView(),
        )


class RoomSetupView(discord.ui.View):
    """The first view /session sends — a single button: Create Room"""

    def __init__(self):
        super().__init__(timeout=300)

    @discord.ui.button(label="🎬 Create Room", style=discord.ButtonStyle.primary)
    async def create_room(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.send_modal(CreateRoomModal())


class SearchCharacterModal(discord.ui.Modal, title="Search Character"):
    query = discord.ui.TextInput(
        label="Character name/show", placeholder="e.g. Jax The Amazing Digital Circus", max_length=100
    )

    async def on_submit(self, interaction: discord.Interaction):
        await interaction.response.defer(thinking=True)
        match = await find_character(str(self.query.value))
        if match is None:
            await interaction.followup.send(
                f"No character found matching '{self.query.value}'. Try a different search term, or check the Vectorize index"
            )
            return

        session = session_store.get_or_create(interaction.guild_id, interaction.user.id)
        session.character_id = match["character_id"]
        session.character_name = match["name"]
        session.custom_reference_audio = False

        await interaction.followup.send(
            f"Found character **{match['name']}** (from {match['source_title']}, "
            f"match score {match['score']:.2f})\n"
            "You can use this character's original voice, or upload your own voice instead (optional)",
            view=CharacterReadyView(),
        )


class SearchCharacterView(discord.ui.View):
    def __init__(self):
        super().__init__(timeout=300)

    @discord.ui.button(label="🔍 Search Character", style=discord.ButtonStyle.primary)
    async def search(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.send_modal(SearchCharacterModal())


async def _save_and_transcribe_reference(
    interaction: discord.Interaction, attachment: discord.Attachment
) -> tuple[str, str]:
    """Saves the uploaded audio as the reference for a new character key + auto-transcribes it.
    Returns (character_key, ref_text)
    """
    character_key = f"custom_{interaction.guild_id}_{interaction.user.id}"
    # Uses config.characters_dir (relative to the root where `python -m bot.main` is run)
    # instead of hardcoding "../", since the bot runs from the project root, not from inside bot/
    voice_dir = os.path.join(config.characters_dir, f"{character_key}_voice")
    os.makedirs(voice_dir, exist_ok=True)
    ref_path = os.path.join(voice_dir, "reference.wav")
    await attachment.save(ref_path)

    # Auto-transcribe the uploaded file to generate reference.txt automatically, so the
    # user doesn't have to type it themselves
    try:
        with open(ref_path, "rb") as f:
            ref_text = await transcribe_audio(f.read())
        with open(os.path.join(voice_dir, "reference.txt"), "w", encoding="utf-8") as f:
            f.write(ref_text)
    except Exception:
        logger.exception("Auto-transcribe reference audio failed")
        ref_text = ""

    return character_key, ref_text


class CharacterReadyView(discord.ui.View):
    def __init__(self):
        super().__init__(timeout=300)

    @discord.ui.button(label="📎 Upload your own voice (optional)", style=discord.ButtonStyle.secondary)
    async def upload_voice(self, interaction: discord.Interaction, button: discord.ui.Button):
        # Note: this button only explains how — the actual upload needs the /upload_voice
        # command (a slash command with an attachment option), because Discord modals
        # can't accept file attachments, and listening to plain messages would require the
        # privileged message_content intent, which isn't used here.
        await interaction.response.send_message(
            "Use the `/upload_voice` command and attach your audio file (.wav/.mp3, short, 5-15s, clear audio) in the `file` option"
        )

    @discord.ui.button(label="▶️ Play (bot joins the room)", style=discord.ButtonStyle.success)
    async def play(self, interaction: discord.Interaction, button: discord.ui.Button):
        session = session_store.get_or_create(interaction.guild_id, interaction.user.id)
        if not session.character_id:
            await interaction.response.send_message("No character selected yet — go back and search for a character first")
            return
        if not session.voice_channel_id:
            await interaction.response.send_message("No room created yet — use `/session` and click Create Room first")
            return

        channel = interaction.guild.get_channel(session.voice_channel_id)
        if channel is None:
            await interaction.response.send_message("The room you created no longer exists (may have been deleted) — try creating a new one with `/session`")
            return

        await interaction.response.defer(thinking=True)
        vc = interaction.guild.voice_client
        if vc is not None and vc.channel.id != channel.id:
            await vc.move_to(channel)
        elif vc is None:
            await channel.connect(cls=voice_recv.VoiceRecvClient)

        # Main control panel (Play/Stop/Save/Upload/Exit) — imported here (not at top level)
        # to avoid a circular import, since talk.py doesn't import back from session.py
        from bot.commands.talk import SessionControlView

        await interaction.followup.send(
            f"🔊 The bot has joined **{channel.name}** — you can talk to **{session.character_name}** now — "
            "click ▶️ Play to start listening, then speak in the voice room",
            view=SessionControlView(interaction.guild_id, interaction.user.id),
        )


def register(tree: app_commands.CommandTree):
    @tree.command(name="session", description="Button-driven room setup: create room -> pick character -> play")
    async def session_cmd(interaction: discord.Interaction):
        await interaction.response.send_message(
            "Starting a new session — click the button below to create a voice room",
            view=RoomSetupView(),
        )

    @tree.command(name="upload_voice", description="Upload your own voice file to replace the character's original voice (optional)")
    @app_commands.describe(file="Audio file .wav/.mp3, short, 5-15s, clear audio")
    async def upload_voice_cmd(interaction: discord.Interaction, file: discord.Attachment):
        await interaction.response.defer(thinking=True)
        character_key, ref_text = await _save_and_transcribe_reference(interaction, file)

        session = session_store.get_or_create(interaction.guild_id, interaction.user.id)
        session.character_id = character_key
        session.character_name = session.character_name or "Custom Voice"
        session.custom_reference_audio = True

        await interaction.followup.send(
            f"✅ Now using your uploaded voice (reference text: \"{ref_text or '(empty)'}\")\n"
            "Click ▶️ Play in `/session` (or call `/talk` if the bot is already in the room)"
        )
