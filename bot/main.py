"""
Discord Voice AI Bot — entrypoint

UX: regular users only use the buttons in the Main Bot UI panel (Admin sets it up once with
/setup_panel). The only remaining typed commands are /setup_panel, /upload_voice, and
/upload_character_info (unavoidable because Discord requires a slash command to attach files or
accept long text — buttons/modals can't do that — modal TextInput is capped at 4000 characters).

Text mode / Voice mode: each room has 2 independent "modes" that can be turned on/off separately
and can both be active at once:
  - 📝 Text mode (room.text_mode_active) — type directly in the voice room's text chat in
    real-time, no need to open a modal each time (see on_message below). Requires the
    message_content intent to be enabled.
  - 🎙️ Voice mode (room.listening_active) — continuously listens to spoken audio (see
    bot/commands/talk.py)
"""
from __future__ import annotations

import logging

import discord
from discord import app_commands

from bot.commands import panel, tune_voice, upload_character_info, upload_voice
from bot.commands.panel import _ensure_voice_connected
from bot.commands.talk import _run_turn
from bot.config import config
from bot.memory.room import room_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

intents = discord.Intents.default()
intents.voice_states = True
# Must enable the message_content intent (privileged — you need to toggle "MESSAGE CONTENT
# INTENT" to green/ON at Discord Developer Portal > this app > Bot first, or the bot will fail
# to log in) because Text mode (above) needs to read the actual messages people type in the room
# in real time, not just respond via a modal anymore.
intents.message_content = True

client = discord.Client(intents=intents)
tree = app_commands.CommandTree(client)

panel.register(tree)
upload_voice.register(tree)
upload_character_info.register(tree)
tune_voice.register(tree)


@client.event
async def on_ready():
    # Must call add_view(timeout=None on MainPanelView) every time the bot starts, otherwise the
    # buttons on the persistent panel (posted earlier by a previous /setup_panel call) stop
    # working after a bot restart.
    client.add_view(panel.MainPanelView())
    await tree.sync()
    logger.info("Logged in as %s (id=%s)", client.user, client.user.id)


@client.event
async def on_message(message: discord.Message):
    # Text mode: if this room has text_mode_active enabled (the "📝 Text Mode" button in
    # RoomControlView), messages typed directly in the voice room's chat are sent straight to
    # the AI, without needing to open a modal each time.
    if message.author.bot:
        return  # Prevent the bot from responding to its own messages (thinking indicator, AI replies, etc.), which would loop forever.

    room = room_store.get(message.channel.id)
    if room is None or not room.text_mode_active:
        return
    if not room.character_id:
        return  # No character selected yet, nothing to do.

    text = message.content.strip()
    if not text:
        return  # Empty message (e.g. an attachment-only message with no text), skip it.

    guild = message.guild
    channel = message.channel
    vc = await _ensure_voice_connected(guild, channel)
    await _run_turn(room, vc, text, channel)


@client.event
async def on_voice_state_update(member: discord.Member, before: discord.VoiceState, after: discord.VoiceState):
    # Update the room's peak_user_count (not counting bots) — used when exporting session data.
    # Check both the channel being left (before) and the channel being joined (after), since
    # either one could be a different room that has an active session.
    if member.bot:
        return
    for channel in (before.channel, after.channel):
        if channel is None:
            continue
        room = room_store.get(channel.id)
        if room is None:
            continue
        current_count = sum(1 for m in channel.members if not m.bot)
        room_store.update_peak(channel.id, current_count)


def run():
    client.run(config.discord_token)


if __name__ == "__main__":
    run()
