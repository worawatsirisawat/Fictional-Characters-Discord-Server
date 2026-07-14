"""
Main Bot UI panel — the single place regular users need to interact with (all buttons/modals,
no need to type a slash command at all except /upload_voice, which is unavoidable since
Discord doesn't support attaching files through a button/modal directly — see the explanation
in the "📎 Upload Session" button below)

Flow: anyone can run /setup_panel once in the desired channel right now (temporary — it used
to be restricted to Admins via default_permissions(administrator=True), but that was removed
as requested to make testing easier; it can be locked back to Admin-only later just by adding
that decorator back) -> posts the persistent panel (MainPanelView)

Click "🎬 Start New Session" -> fill in room name/user cap -> creates a voice room in the same
Category as the channel with this panel, always -> click "🔍 Search Character" -> once found,
shows RoomControlView
(📝 Text Mode / ▶️ Voice Mode-⏸️ Pause / 📎 Upload Session / 💾 Export Session / 🚪 End Session)

Text mode and Voice mode are independent "modes" that can be toggled on/off separately, not a
single one-shot button like before:
  - 📝 Text Mode: once on, you can type directly in the voice room's chat in real time (needs
    the message_content intent enabled in the Developer Portal — see bot/main.py), no more
    opening a modal each time
  - ▶️ Voice Mode (Play/Pause): continuous live speech listening, an experimental mode, because
    Discord's new voice encryption (DAVE) has temporarily broken the bot's ability to receive
    audio from the room (a Discord-side issue, see _VOICE_DISCLAIMER below)

End Session can only be clicked by the room's creator, or someone with the Administrator
permission per their Discord role (prevents other people in the room from accidentally/
mischievously ending the creator's session).
"""
from __future__ import annotations

import asyncio
import logging

import discord
from discord import app_commands
from discord.ext import voice_recv

from bot.clients.character_fetcher import fetch_and_index_character, index_character_from_text
from bot.clients.vectorize_client import find_character
from bot.commands.tune_voice import TuneVoiceHub
from bot.commands.character import build_character_system_prompt
from bot.commands.talk import _listen_loop, _run_turn
from bot.memory.room import room_store

logger = logging.getLogger(__name__)

# Discord has mandated DAVE (end-to-end voice encryption) for every voice room since March 2,
# 2026, which broke voice-receive libraries for nearly every bot in every language — not just
# this one, and not a bug in our code (see GitHub issue #53 on discord-ext-voice-recv and
# discordjs/discord.js#11419, which hit the same problem). The Play button still tries to
# listen anyway, in case some packets get through, or in case Discord/the library fixes this
# in the future without needing any changes on our side.
_VOICE_DISCLAIMER = (
    "⚠️ **Note:** Discord recently changed its voice encryption system (DAVE), which has "
    "temporarily broken voice-receive for nearly every bot (a Discord-side issue, not this "
    "bot's) — the system will still try to listen anyway. "
    "**If it actually works for you, please let an Admin know it's working again.** In the "
    "meantime, 📝 Text Mode is recommended instead."
)


class CreateSessionModal(discord.ui.Modal, title="Start New Session"):
    room_name = discord.ui.TextInput(label="Room name", placeholder="e.g. Jax's Circus", max_length=80)
    max_users = discord.ui.TextInput(
        label="User cap (0 = unlimited)", placeholder="5", default="5", max_length=3
    )

    async def on_submit(self, interaction: discord.Interaction):
        # Defer immediately — Discord only gives 3 seconds for the initial interaction
        # response, and create_voice_channel() + channel.send() below routinely take longer
        # than that (especially under any network latency), which used to fail with
        # "This interaction failed" shown to the user even though the room actually got
        # created successfully underneath (the room embed appeared, but the interaction
        # itself had already timed out by the time we tried to respond to it). Deferring
        # first buys the full follow-up window (15 minutes) instead of just 3 seconds.
        await interaction.response.defer(ephemeral=True, thinking=True)

        try:
            limit = int(self.max_users.value)
        except ValueError:
            limit = 0

        guild = interaction.guild
        # Always the same Category as the channel with the central UI panel (as agreed) —
        # interaction.channel here is the channel where "Start New Session" was clicked, which
        # is the channel with the panel.
        category = interaction.channel.category if interaction.channel else None

        try:
            channel = await guild.create_voice_channel(
                name=str(self.room_name.value),
                user_limit=limit if limit > 0 else None,
                category=category,
                reason=f"Session started by {interaction.user} (Main Bot UI)",
            )
        except discord.Forbidden:
            await interaction.followup.send(
                "❌ The bot doesn't have permission to create voice channels. Check "
                "Server Settings > Roles > (bot's role) and enable **Manage Channels** first",
                ephemeral=True,
            )
            return
        except discord.HTTPException as e:
            await interaction.followup.send(f"❌ Failed to create the room: {e}", ephemeral=True)
            return

        room_store.create(
            room_id=channel.id,
            guild_id=guild.id,
            creator_id=interaction.user.id,
            room_name=str(self.room_name.value),
            max_users=limit if limit > 0 else None,
        )

        # All following steps (character search, conversation, control buttons) happen in the
        # voice room's own chat, not the channel with the central panel — the central panel
        # channel's only job is to "start a session".
        room_embed = discord.Embed(
            title=f"🎬 Room {channel.name} is ready",
            description="Next step: click the button below to search for a character to talk to",
            color=discord.Color.green(),
        )
        room_embed.add_field(name="Created by", value=interaction.user.mention, inline=True)
        room_embed.add_field(
            name="User cap", value=str(limit) if limit > 0 else "Unlimited", inline=True
        )
        await channel.send(embed=room_embed, view=SearchCharacterView(channel.id))
        await interaction.followup.send(
            f"✅ Created room **{channel.name}** — head to that voice room to continue",
            ephemeral=True,
        )


class SearchCharacterModal(discord.ui.Modal, title="Search Character"):
    query = discord.ui.TextInput(
        label="Character name/show", placeholder="e.g. Jax The Amazing Digital Circus", max_length=100
    )
    # Optional — for small characters with neither a Wikipedia page nor a Fandom wiki (e.g.
    # characters from a niche YouTube video, or your own OC). Paste the lore/personality here
    # instead and the system will skip the online search entirely, using this text directly
    # (see character_fetcher.index_character_from_text). Discord caps the placeholder at 100
    # characters (a different limit from max_length on the actual field value, which allows up
    # to 4000) — writing it too long previously made the modal error out on open.
    custom_info = discord.ui.TextInput(
        label="Character info (optional if not on a wiki)",
        style=discord.TextStyle.paragraph,
        placeholder="Paste the character's lore/personality if there's no wiki page (optional)",
        max_length=4000,
        required=False,
    )

    def __init__(self, room_id: int):
        super().__init__()
        self.room_id = room_id

    async def on_submit(self, interaction: discord.Interaction):
        # No longer ephemeral — posts in the voice room's actual chat so everyone in the room
        # sees the selected character and the shared control buttons.
        await interaction.response.defer(thinking=True)
        room = room_store.get(self.room_id)
        if room is None:
            await interaction.followup.send("This room has already been closed — click 🎬 Start New Session again", ephemeral=True)
            return

        custom_text = str(self.custom_info.value).strip() if self.custom_info.value else ""

        if custom_text:
            # The user pasted their own info — skip the database/online search entirely and use it directly.
            try:
                match = await index_character_from_text(str(self.query.value), custom_text)
            except Exception:
                logger.exception("Failed to index user-provided character data (name=%r)", str(self.query.value))
                match = None
        else:
            match = await find_character(str(self.query.value))
            if match is None:
                # Not found in the database — try a live auto-fetch from Wikipedia/Fandom
                # before reporting "not found" (fetch-on-demand RAG — see
                # bot/clients/character_fetcher.py). The first time will be a bit slow since
                # it needs to scrape + summarize with the LLM + embed every chunk, but it'll be
                # found instantly the next time.
                try:
                    match = await fetch_and_index_character(str(self.query.value))
                except Exception:
                    logger.exception("Auto-fetch character failed (query=%r)", str(self.query.value))
                    match = None

        if match is None:
            await interaction.followup.send(
                f"No character found matching '{self.query.value}' in the database, Wikipedia, Fandom wikis, or the SCP Foundation wiki\n"
                "Try spelling the name + show title more precisely (e.g. `Jax Amazing Digital Circus`), or "
                "search again and paste the character's lore/personality yourself into the "
                "**Character info (optional)** field "
                "(good for characters from small videos or OCs with no wiki page at all)",
                ephemeral=True,
            )
            return

        room.character_id = match["character_id"]
        room.character_name = match["name"]
        room.character_detail = match["personality_summary"]
        room.custom_reference_audio = False

        char_embed = discord.Embed(
            title=f"🎭 {match['name']}",
            description=match["personality_summary"],
            color=discord.Color.gold(),
        )
        char_embed.add_field(name="Source", value=match["source_title"], inline=False)
        char_embed.add_field(
            name="Start chatting now",
            value=(
                "📝 **Text Mode** (recommended — once on, type directly in this room, the bot voices its replies too)\n"
                "▶️ **Voice Mode** — live spoken conversation mode (Beta, may not work right now)"
            ),
            inline=False,
        )
        await interaction.followup.send(embed=char_embed, view=RoomControlView(self.room_id))


class SearchCharacterView(discord.ui.View):
    def __init__(self, room_id: int):
        super().__init__(timeout=300)
        self.room_id = room_id

    @discord.ui.button(label="🔍 Search Character", style=discord.ButtonStyle.primary)
    async def search(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.send_modal(SearchCharacterModal(self.room_id))


async def _ensure_voice_connected(guild: discord.Guild, channel: discord.VoiceChannel):
    """Connects the bot to the voice room (if not already connected) — used by both Voice mode
    and Text mode (needs to be in the room to play back replies, even when the input is text).
    self_deaf=False is important — if the bot connects deafened, it won't hear anyone at all
    (only matters for voice mode, which tries to listen, but it's set unconditionally since
    there's no downside).
    """
    vc = guild.voice_client
    if vc is not None and vc.channel.id != channel.id:
        await vc.move_to(channel)
        return vc
    if vc is None:
        return await channel.connect(cls=voice_recv.VoiceRecvClient, self_deaf=False, self_mute=False)
    return vc


class RoomControlView(discord.ui.View):
    """The room's control panel — Text Mode (toggle, recommended) / Voice Mode Play-Pause
    (toggle, beta because Discord's DAVE encryption has temporarily broken listening, see
    _VOICE_DISCLAIMER) / Upload / Export / End — Text mode and Voice mode are independent and
    can both be on at once. End Session can only be clicked by the room's creator or someone
    with the Administrator permission.
    """

    def __init__(self, room_id: int):
        super().__init__(timeout=None)  # the room's main control panel shouldn't expire while in use
        self.room_id = room_id

    def _can_end(self, interaction: discord.Interaction, room) -> bool:
        return interaction.user.id == room.creator_id or interaction.user.guild_permissions.administrator

    @discord.ui.button(label="📝 Text Mode: OFF", style=discord.ButtonStyle.primary)
    async def toggle_text_mode(self, interaction: discord.Interaction, button: discord.ui.Button):
        """Toggles Text mode — once on, you can type directly in the voice room's chat in real
        time (see on_message in bot/main.py), no more opening a modal each time. Once off, the
        bot goes quiet and won't reply to messages typed there.
        """
        room = room_store.get(self.room_id)
        if room is None:
            await interaction.response.send_message("This room has already been closed", ephemeral=True)
            return
        if not room.character_id:
            await interaction.response.send_message("No character selected yet", ephemeral=True)
            return

        room.text_mode_active = not room.text_mode_active

        if room.text_mode_active:
            channel = interaction.guild.get_channel(self.room_id)
            if channel is not None:
                await _ensure_voice_connected(interaction.guild, channel)  # stay connected, ready to voice replies
            button.label = "📝 Text Mode: ON"
            button.style = discord.ButtonStyle.success
            await interaction.response.edit_message(view=self)
            await interaction.followup.send(
                f"📝 Text mode is on — type directly in this chat to talk to **{room.character_name}** "
                "(no need to press any button) — click this button again to turn it off",
            )
        else:
            button.label = "📝 Text Mode: OFF"
            button.style = discord.ButtonStyle.primary
            await interaction.response.edit_message(view=self)
            await interaction.followup.send("📝 Text mode is off — the bot will no longer reply to messages typed in this room")

    @discord.ui.button(label="▶️ Voice Mode (Play - Beta)", style=discord.ButtonStyle.success)
    async def play(self, interaction: discord.Interaction, button: discord.ui.Button):
        room = room_store.get(self.room_id)
        if room is None:
            await interaction.response.send_message("This room has already been closed", ephemeral=True)
            return
        if not room.character_id:
            await interaction.response.send_message("No character selected yet", ephemeral=True)
            return
        channel = interaction.guild.get_channel(self.room_id)
        if channel is None:
            await interaction.response.send_message("The voice room is gone (may have been deleted)", ephemeral=True)
            return
        if room.listening_active:
            await interaction.response.send_message("Already listening", ephemeral=True)
            return

        await interaction.response.defer(thinking=True)
        vc = await _ensure_voice_connected(interaction.guild, channel)

        room.listening_active = True
        room._listen_task = asyncio.create_task(_listen_loop(room, interaction.channel, vc))

        await interaction.followup.send(
            f"🎙️ {room.character_name} has joined **{channel.name}** and is listening (experimental mode)\n\n"
            + _VOICE_DISCLAIMER
        )

    @discord.ui.button(label="⏸️ Pause", style=discord.ButtonStyle.secondary)
    async def pause(self, interaction: discord.Interaction, button: discord.ui.Button):
        room = room_store.get(self.room_id)
        if room is None:
            await interaction.response.send_message("This room has already been closed", ephemeral=True)
            return
        room.listening_active = False
        room.pause_count += 1
        if room._active_task is not None and not room._active_task.done():
            room._active_task.cancel()
        await interaction.response.send_message("⏸️ Paused listening (the bot is still in the room, click ▶️ Play to resume)")

    @discord.ui.button(label="🎚️ Tune Voice", style=discord.ButtonStyle.secondary)
    async def tune_voice(self, interaction: discord.Interaction, button: discord.ui.Button):
        room = room_store.get(self.room_id)
        if room is None:
            await interaction.response.send_message("This room has already been closed", ephemeral=True)
            return
        if not room.character_id:
            await interaction.response.send_message("No character selected yet", ephemeral=True)
            return
        await interaction.response.send_message(
            f"🎚️ Voice tuning for **{room.character_name}** — pick an option below:\n"
            "🎲 **Random Tune** for a quick one-off test, ✨ **Auto Tune** to compare 3 candidates "
            "at once and pick the best, 🛠️ **Manual Tune** for exact values, or ❓ **Tuning Guide** "
            "for an explanation of what each setting does.",
            view=TuneVoiceHub(self.room_id),
            ephemeral=True,
        )

    @discord.ui.button(label="📎 Upload Session", style=discord.ButtonStyle.secondary)
    async def upload_hint(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.send_message(
            "Discord doesn't support attaching files/typing long text through a button directly "
            "(a platform limitation, not this bot's) — use these commands instead, the bot will "
            "automatically know which room you're in:\n"
            "• `/upload_voice` — attach the character's original voice file\n"
            "• `/upload_character_info` — provide the character's lore/personality (text or a "
            ".txt file) + an original voice sample, for characters with no wiki page\n"
            "• `/tune_voice` — test and save custom voice sampling settings for this character "
            "(if replies sometimes sound rough/hoarse, this lets you fix it per character), or "
            "use the 🎚️ Tune Voice button above for a guided version",
            ephemeral=True,
        )

    @discord.ui.button(label="💾 Export Session", style=discord.ButtonStyle.secondary)
    async def export(self, interaction: discord.Interaction, button: discord.ui.Button):
        room = room_store.get(self.room_id)
        if room is None or not room.turns:
            await interaction.response.send_message("No conversation to export yet", ephemeral=True)
            return
        await interaction.response.defer(thinking=True, ephemeral=True)
        txt_path = room.dump_to_txt()
        json_path = await room.export_finetune_data()
        await interaction.followup.send(
            "💾 Exported (a local copy has also been kept for finetuning)",
            files=[discord.File(txt_path), discord.File(json_path)],
            ephemeral=True,
        )

    @discord.ui.button(label="🚪 End Session", style=discord.ButtonStyle.danger)
    async def end(self, interaction: discord.Interaction, button: discord.ui.Button):
        room = room_store.get(self.room_id)
        if room is None:
            await interaction.response.send_message("This session has already ended", ephemeral=True)
            return
        if not self._can_end(interaction, room):
            await interaction.response.send_message(
                "❌ Only the room's creator or an Admin can click End Session", ephemeral=True
            )
            return

        room.listening_active = False
        if room._active_task is not None and not room._active_task.done():
            room._active_task.cancel()
        if room._listen_task is not None and not room._listen_task.done():
            room._listen_task.cancel()

        await interaction.response.defer(thinking=True)

        vc = interaction.guild.voice_client
        if vc is not None and vc.channel.id == self.room_id:
            await vc.disconnect(force=True)

        channel = interaction.guild.get_channel(self.room_id)
        popped = room_store.pop(self.room_id)

        files = []
        if popped is not None and popped.turns:
            files.append(discord.File(popped.dump_to_txt()))
            files.append(discord.File(await popped.export_finetune_data()))

        # Delete the voice channel when the session ends (as requested — don't leave dead rooms lying around)
        if channel is not None:
            try:
                await channel.delete(reason="End Session")
            except discord.HTTPException:
                logger.exception("Failed to delete voice channel on End Session")

        for child in self.children:
            child.disabled = True
        if interaction.message is not None:
            await interaction.message.edit(view=self)

        end_embed = discord.Embed(
            title="🚪 Session ended",
            description="Voice room deleted" + (" (log files attached)" if files else ""),
            color=discord.Color.red(),
        )
        if popped is not None:
            end_embed.add_field(name="Character", value=popped.character_name or "-", inline=True)
            end_embed.add_field(name="Turn count", value=str(len(popped.turns)), inline=True)
        if files:
            await interaction.followup.send(embed=end_embed, files=files)
        else:
            await interaction.followup.send(embed=end_embed)


class MainPanelView(discord.ui.View):
    """The persistent panel posted once via /setup_panel, a single button: Start New Session.
    timeout=None + a fixed custom_id means the button still works even after a bot restart
    (Discord keeps the view attached to the message, but the callback gets re-resolved from
    the custom_id on on_ready if the persistent view is registered see bot/main.py)
    """
    
    def __init__(self):
        super().__init__(timeout=None)

    @discord.ui.button(
        label="🎬 Start New Session",
        style=discord.ButtonStyle.primary,
        custom_id="main_panel_create_session",
    )
    async def create_session(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.send_modal(CreateSessionModal())


def register(tree: app_commands.CommandTree):
    # Temporary: removed @app_commands.default_permissions(administrator=True) so anyone can
    # run this for now (as requested, to make testing easier without waiting on an Admin) — the
    # decorator can be added back above the def anytime to lock it back to Admin-only.
    @tree.command(name="setup_panel", description="Posts the persistent central UI panel in this channel — that's all regular users need")
    async def setup_panel(interaction: discord.Interaction):
        embed = discord.Embed(
            title="🎮 Main Bot UI",
            description=(
                "Click the button below to start a Session talking to an AI character — a new "
                "voice room will always be created in the same Category as this channel"
            ),
            color=discord.Color.blurple(),
        )
        embed.add_field(
            name="Steps",
            value=(
                "1️⃣ 🎬 **Start New Session**\n"
                "2️⃣ 🔍 **Search Character**\n"
                "3️⃣ 📝 **Text Mode** (recommended)"
            ),
            inline=False,
        )
        embed.add_field(
            name="▶️ Voice Mode (live spoken conversation)",
            value=(
                "Still **Beta** because Discord recently changed its voice encryption system "
                "(DAVE) it may not work in some cases. 📝 Text Mode is recommended instead for "
                "now. It can be on at the same time as Voice Mode (the two modes are independent)."
            ),
            inline=False,
        )
        embed.add_field(
            name="⚠️ Notice",
            value=(
                "This bot runs entirely on the owner's own computer. it only works while that "
                "machine is turned on and the bot is actively running. If commands aren't "
                "responding, the bot is probably just offline right now please contact the "
                " owner to have it turned back on."
            ),
            inline=False,
        )
        embed.set_footer(text="Click the button below to get started")
        await interaction.response.send_message(embed=embed, view=MainPanelView())
