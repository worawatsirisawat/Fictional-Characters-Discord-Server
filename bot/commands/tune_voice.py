"""
Voice tuning — lets a user test candidate GPT-SoVITS sampling values (seed, temperature, top_k,
top_p, repetition_penalty, speed_factor) against the current room's character before committing
to them, instead of only having one fixed global setting for every character.

Two ways to reach it:
  1. The `/tune_voice` slash command — full manual control over every value in one line.
  2. The "🎚️ Tune Voice" button, shown right alongside the Main Bot UI's room controls as soon as
     a character is selected (see bot/commands/panel.py::RoomControlView). Opens TuneVoiceHub,
     which offers 4 entry points instead of requiring you to already know what values to try:
       - 🎲 Random Tune — one quick test with a freshly randomized seed, for fast iteration
       - ✨ Auto Tune — generates 3 candidates at once with different random seeds, then a
         dropdown to pick whichever one sounds best (this is the closest thing to "automatic"
         that's honestly possible — there's no way to *algorithmically* judge which take sounds
         best without a human listening, so "auto" here means "auto-generate options for you to
         judge", not "auto-pick for you")
       - 🛠️ Manual Tune — a modal with exact numeric fields, same power as /tune_voice
       - ❓ Tuning Guide — explains what each parameter actually does and how to use this well

Whichever path is used, nothing is saved until "💾 Save as default for this character" is
clicked — every test is just a preview. Saved settings live at
data-pipeline/characters/<character_id>_voice/tts_params.json and are exported back to the user
as a file attachment when saved.

Only affects the GPT-SoVITS engine — if local-gpu-service is running with TTS_ENGINE=piper,
these settings are silently ignored server-side (Piper has no equivalent sampling parameters;
its voice comes from a fixed model file instead).
"""
from __future__ import annotations

import io
import json
import logging
import os
import random

import discord
from discord import app_commands

from bot.clients.modal_client import synthesize_speech
from bot.config import config
from bot.memory.room import room_store

logger = logging.getLogger(__name__)

_TEST_TEXT_DEFAULT = "Hello there, this is a quick voice test."
_SEED_MAX = 2**31 - 1
_AUTO_TUNE_CANDIDATES = 3
# Random/Auto Tune vary the SEED to compare voice takes, but a fully random seed combined with
# the normal, fairly permissive global temperature/top_k occasionally lands on a hallucinated
# draw (GPT-SoVITS says something unrelated to the input text entirely, e.g. "random words"
# instead of the actual test phrase). So every random-seed test is biased toward more
# literal/conservative decoding — and (important, previously a real bug) this full bundle
# (seed + temperature + top_k), not just the seed alone, is what gets saved when a user approves
# a take, since replaying only the seed under different sampling values is a different draw
# entirely and defeats the point of tuning. Manual Tune still allows the full normal range.
_RANDOM_SEED_TEMPERATURE = 0.4
_RANDOM_SEED_TOP_K = 5

_GUIDE_TEXT = (
    "**seed** — which random \"take\" the model draws. The single most useful thing to change: "
    "same seed + same text always gives the exact same audio, so trying a handful of seeds and "
    "keeping the cleanest-sounding one is usually all you need.\n\n"
    "**temperature** (default 0.6) — how conservative the sampling is. Lower (e.g. 0.3-0.5) = "
    "steadier and more consistent, but can sound a bit flat/monotone. Higher (e.g. 0.8-1.0) = "
    "more expressive, but more likely to occasionally sound rough or unstable.\n\n"
    "**top_k** / **top_p** (defaults 15 / 1.0) — narrow or widen the pool of sounds the model is "
    "allowed to pick from at each step. Usually fine left alone — only worth touching if a "
    "character's voice sounds consistently \"off\" in the same way across every seed.\n\n"
    "**repetition_penalty** (default 1.35) — discourages the model from looping/stuttering on the "
    "same sound. Raise slightly if you hear stuttering, lower slightly if speech sounds "
    "unnaturally clipped.\n\n"
    "**speed_factor** (default 1.0) — playback speed multiplier, no effect on voice quality itself.\n\n"
    "**Suggested workflow:** start with 🎲 Random Tune or ✨ Auto Tune a few times to find a seed "
    "that sounds clean. Only reach for 🛠️ Manual Tune / temperature-and-below if every seed shares "
    "the same problem (e.g. always too flat, always a bit unstable)."
)


def _tts_params_path(character_id: str) -> str:
    return os.path.join(config.characters_dir, f"{character_id}_voice", "tts_params.json")


def _load_saved_params(character_id: str) -> dict:
    path = _tts_params_path(character_id)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        logger.exception("Failed to read existing tts_params.json for character '%s'", character_id)
        return {}


def _save_params(character_id: str, overrides: dict) -> dict:
    merged = _load_saved_params(character_id)
    merged.update(overrides)
    path = _tts_params_path(character_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    return merged


async def _generate_test_clip(character_id: str, text: str, overrides: dict) -> bytes:
    return await synthesize_speech(text, character_id=character_id, tts_overrides=overrides or None)


class TuneResultView(discord.ui.View):
    """Shown after a single test clip is generated — lets the user persist the tested values (or
    reset back to the global default) for this specific character."""

    def __init__(self, character_id: str, character_name: str, tested_overrides: dict):
        super().__init__(timeout=300)
        self.character_id = character_id
        self.character_name = character_name
        self.tested_overrides = tested_overrides

    @discord.ui.button(label="💾 Save as default for this character", style=discord.ButtonStyle.success)
    async def save(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not self.tested_overrides:
            await interaction.response.send_message(
                "Nothing to save — this test didn't change any values from what's already in effect.",
                ephemeral=True,
            )
            return

        merged = _save_params(self.character_id, self.tested_overrides)
        await interaction.response.send_message(
            f"💾 Saved as the default voice settings for **{self.character_name}** — every reply "
            "from this character will use these from now on, in every room, until changed again.\n"
            "Here's the exported settings file:",
            file=discord.File(io.BytesIO(json.dumps(merged, indent=2).encode("utf-8")), filename=f"{self.character_id}_tts_params.json"),
        )

    @discord.ui.button(label="🔄 Reset to global default", style=discord.ButtonStyle.secondary)
    async def reset(self, interaction: discord.Interaction, button: discord.ui.Button):
        path = _tts_params_path(self.character_id)
        if os.path.exists(path):
            os.remove(path)
            await interaction.response.send_message(
                f"🔄 Removed the saved custom settings for **{self.character_name}** — this character "
                "now uses the same fixed global defaults as every other character again.",
            )
        else:
            await interaction.response.send_message(
                f"**{self.character_name}** doesn't have any custom saved settings to reset — it's "
                "already using the global default.",
                ephemeral=True,
            )


class _CandidatePickSelect(discord.ui.Select):
    def __init__(self, character_id: str, character_name: str, candidates: list[dict]):
        self.character_id = character_id
        self.character_name = character_name
        self.candidates = candidates
        options = [
            discord.SelectOption(label=f"Candidate {i + 1} (seed={c['seed']})", value=str(i))
            for i, c in enumerate(candidates)
        ]
        super().__init__(placeholder="Pick whichever candidate sounded best...", options=options)

    async def callback(self, interaction: discord.Interaction):
        chosen = self.candidates[int(self.values[0])]
        merged = _save_params(self.character_id, chosen)
        await interaction.response.send_message(
            f"💾 Saved candidate seed={chosen['seed']} as the default voice for **{self.character_name}**.\n"
            "Here's the exported settings file:",
            file=discord.File(io.BytesIO(json.dumps(merged, indent=2).encode("utf-8")), filename=f"{self.character_id}_tts_params.json"),
        )


class MultiTuneResultView(discord.ui.View):
    """Shown after Auto Tune generates several candidates at once — a dropdown to pick and save
    whichever one sounded best, instead of a single save/reset pair."""

    def __init__(self, character_id: str, character_name: str, candidates: list[dict]):
        super().__init__(timeout=300)
        self.add_item(_CandidatePickSelect(character_id, character_name, candidates))


class ManualTuneModal(discord.ui.Modal, title="Manual Voice Tune"):
    seed = discord.ui.TextInput(label="Seed (blank = keep current)", required=False, max_length=10)
    temperature = discord.ui.TextInput(label="Temperature, e.g. 0.6 (blank = keep current)", required=False, max_length=10)
    top_k = discord.ui.TextInput(label="Top-k, e.g. 15 (blank = keep current)", required=False, max_length=10)
    top_p = discord.ui.TextInput(label="Top-p, e.g. 1.0 (blank = keep current)", required=False, max_length=10)
    speed_factor = discord.ui.TextInput(label="Speed factor, e.g. 1.0 (blank = keep current)", required=False, max_length=10)

    def __init__(self, room_id: int, character_id: str, character_name: str):
        super().__init__()
        self.room_id = room_id
        self.character_id = character_id
        self.character_name = character_name

    async def on_submit(self, interaction: discord.Interaction):
        overrides: dict = {}
        errors: list[str] = []
        for field, name, caster in (
            (self.seed, "seed", int),
            (self.temperature, "temperature", float),
            (self.top_k, "top_k", int),
            (self.top_p, "top_p", float),
            (self.speed_factor, "speed_factor", float),
        ):
            raw = str(field.value).strip()
            if not raw:
                continue
            try:
                overrides[name] = caster(raw)
            except ValueError:
                errors.append(f"`{name}` value \"{raw}\" isn't a valid number, ignored")

        await interaction.response.defer(thinking=True)
        try:
            audio_bytes = await _generate_test_clip(self.character_id, _TEST_TEXT_DEFAULT, overrides)
        except Exception:
            logger.exception("Manual tune test synthesis failed (character_id=%s)", self.character_id)
            await interaction.followup.send(
                "❌ Test synthesis failed — check that local-gpu-service (tts_server) is running and reachable",
                ephemeral=True,
            )
            return

        note = ", ".join(f"{k}={v}" for k, v in overrides.items()) if overrides else "no values changed"
        error_note = ("\n⚠️ " + "; ".join(errors)) if errors else ""
        await interaction.followup.send(
            f"🎧 Manual test clip for **{self.character_name}** ({note}){error_note}",
            file=discord.File(io.BytesIO(audio_bytes), filename="tuned_test.wav"),
            view=TuneResultView(self.character_id, self.character_name, overrides),
        )


class TuneVoiceHub(discord.ui.View):
    """The entry point shown by the "🎚️ Tune Voice" button — 4 ways in, for anyone who doesn't
    already know exactly which numeric values they want to try."""

    def __init__(self, room_id: int):
        super().__init__(timeout=300)
        self.room_id = room_id

    def _get_room_and_character(self, interaction: discord.Interaction):
        room = room_store.get(self.room_id)
        if room is None or not room.character_id:
            return None
        return room

    @discord.ui.button(label="🎲 Random Tune", style=discord.ButtonStyle.primary)
    async def random_tune(self, interaction: discord.Interaction, button: discord.ui.Button):
        room = self._get_room_and_character(interaction)
        if room is None:
            await interaction.response.send_message("No character selected in this room, or the room is closed.", ephemeral=True)
            return

        await interaction.response.defer(thinking=True)
        seed = random.randint(0, _SEED_MAX)
        # Bug fixed here: this used to bias temperature/top_k down for the TEST clip only and
        # save ONLY the seed, on the theory that the bias was "just for comparison, not meant to
        # become the permanent setting." That reasoning was wrong in practice — GPT-SoVITS's
        # sampling isn't "seed picks the take, temperature/top_k just add noise on top." The same
        # seed run through a different temperature/top_k produces a genuinely different draw
        # (temperature rescales the probability distribution before the RNG ever samples from
        # it). So saving only the seed meant the config a user approved during tuning ("good and
        # clean") was never the config actually used in real conversation (which fell back to the
        # harsher global default temperature=0.6/top_k=15) — the exact cause of "sounds hoarse in
        # real chat despite testing clean." Fix: save the FULL config that was actually tested and
        # approved, seed included, so what you hear during tuning is exactly what gets replayed.
        test_overrides = {"seed": seed, "temperature": _RANDOM_SEED_TEMPERATURE, "top_k": _RANDOM_SEED_TOP_K}
        save_overrides = dict(test_overrides)
        try:
            audio_bytes = await _generate_test_clip(room.character_id, _TEST_TEXT_DEFAULT, test_overrides)
        except Exception:
            logger.exception("Random tune test synthesis failed (character_id=%s)", room.character_id)
            await interaction.followup.send(
                "❌ Test synthesis failed — check that local-gpu-service (tts_server) is running and reachable",
                ephemeral=True,
            )
            return

        await interaction.followup.send(
            f"🎲 Random test clip for **{room.character_name}** (seed={seed})\n"
            "Sounds good? Click 💾 Save. Otherwise just click 🎲 Random Tune again for another roll.",
            file=discord.File(io.BytesIO(audio_bytes), filename="tuned_test.wav"),
            view=TuneResultView(room.character_id, room.character_name, save_overrides),
        )

    @discord.ui.button(label="✨ Auto Tune (compare 3)", style=discord.ButtonStyle.primary)
    async def auto_tune(self, interaction: discord.Interaction, button: discord.ui.Button):
        room = self._get_room_and_character(interaction)
        if room is None:
            await interaction.response.send_message("No character selected in this room, or the room is closed.", ephemeral=True)
            return

        await interaction.response.defer(thinking=True)
        seeds = [random.randint(0, _SEED_MAX) for _ in range(_AUTO_TUNE_CANDIDATES)]
        # Same reasoning as Random Tune: bias temperature/top_k down for the test audio only, so
        # all 3 candidates actually say the test phrase instead of occasionally hallucinating —
        # but only the seed gets saved if one is picked (see save_candidates below).
        test_overrides_list = [
            {"seed": s, "temperature": _RANDOM_SEED_TEMPERATURE, "top_k": _RANDOM_SEED_TOP_K} for s in seeds
        ]
        # Same fix as Random Tune above — save the exact config that produced the candidate the
        # user picks (seed + temperature + top_k), not just the seed, so the approved take is
        # reproduced exactly in real conversation instead of silently reverting to harsher
        # sampling values that were never actually heard/approved.
        save_candidates = [dict(o) for o in test_overrides_list]
        files: list[discord.File] = []
        try:
            for i, test_overrides in enumerate(test_overrides_list):
                audio_bytes = await _generate_test_clip(room.character_id, _TEST_TEXT_DEFAULT, test_overrides)
                files.append(discord.File(io.BytesIO(audio_bytes), filename=f"candidate_{i + 1}_seed{seeds[i]}.wav"))
        except Exception:
            logger.exception("Auto tune test synthesis failed (character_id=%s)", room.character_id)
            await interaction.followup.send(
                "❌ Test synthesis failed partway through — check that local-gpu-service (tts_server) "
                "is running and reachable",
                ephemeral=True,
            )
            return

        await interaction.followup.send(
            f"✨ Generated {_AUTO_TUNE_CANDIDATES} candidates for **{room.character_name}** "
            "(this took a while — GPT-SoVITS is slow on CPU). Listen to each attachment, then pick "
            "the best one from the dropdown below to save it.",
            files=files,
            view=MultiTuneResultView(room.character_id, room.character_name, save_candidates),
        )

    @discord.ui.button(label="🛠️ Manual Tune", style=discord.ButtonStyle.secondary)
    async def manual_tune(self, interaction: discord.Interaction, button: discord.ui.Button):
        room = self._get_room_and_character(interaction)
        if room is None:
            await interaction.response.send_message("No character selected in this room, or the room is closed.", ephemeral=True)
            return
        await interaction.response.send_modal(ManualTuneModal(self.room_id, room.character_id, room.character_name))

    @discord.ui.button(label="❓ Tuning Guide", style=discord.ButtonStyle.secondary)
    async def guide(self, interaction: discord.Interaction, button: discord.ui.Button):
        embed = discord.Embed(title="🎚️ Voice Tuning Guide", description=_GUIDE_TEXT, color=discord.Color.blurple())
        embed.set_footer(text="Only affects the GPT-SoVITS engine, not Piper.")
        await interaction.response.send_message(embed=embed, ephemeral=True)


def register(tree: app_commands.CommandTree):
    @tree.command(name="tune_voice", description="Test GPT-SoVITS voice settings for this room's character before saving them")
    @app_commands.describe(
        text="Test phrase to speak (default: a short generic test line)",
        seed="Fixed random seed — same seed = same output every time (try a few, keep the best)",
        temperature="Sampling variance, lower = steadier/more conservative (default 0.6)",
        top_k="Top-k sampling cutoff (default 15)",
        top_p="Top-p sampling cutoff (default 1.0)",
        repetition_penalty="Penalty against repeating sounds (default 1.35)",
        speed_factor="Playback speed multiplier, 1.0 = normal (default 1.0)",
    )
    async def tune_voice_cmd(
        interaction: discord.Interaction,
        text: str | None = None,
        seed: int | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        speed_factor: float | None = None,
    ):
        room = room_store.get_by_user_voice(interaction.user)
        if room is None:
            await interaction.response.send_message(
                "You need to be in a voice channel with an open Session before you can tune a voice "
                "(click 🎬 Start New Session in the Main Bot UI panel first)",
                ephemeral=True,
            )
            return
        if not room.character_id:
            await interaction.response.send_message("No character selected yet in this room", ephemeral=True)
            return

        overrides = {
            k: v
            for k, v in {
                "seed": seed,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
                "speed_factor": speed_factor,
            }.items()
            if v is not None
        }

        await interaction.response.defer(thinking=True)

        test_text = (text or _TEST_TEXT_DEFAULT).strip()
        try:
            audio_bytes = await _generate_test_clip(room.character_id, test_text, overrides)
        except Exception:
            logger.exception("Voice tuning test synthesis failed (character_id=%s)", room.character_id)
            await interaction.followup.send(
                "❌ Test synthesis failed — check that local-gpu-service (tts_server) is running and reachable",
                ephemeral=True,
            )
            return

        values_note = (
            ", ".join(f"{k}={v}" for k, v in overrides.items())
            if overrides
            else "no values changed — this is a preview of the currently active settings"
        )
        await interaction.followup.send(
            f"🎧 Test clip for **{room.character_name}** ({values_note})\n"
            "If this sounds good, click 💾 Save below. If not, run `/tune_voice` again with "
            "different values — nothing is saved yet.\n"
            "(Note: this only has an effect if local-gpu-service is running with TTS_ENGINE=gpt_sovits — "
            "with Piper these settings don't apply.)",
            file=discord.File(io.BytesIO(audio_bytes), filename="tuned_test.wav"),
            view=TuneResultView(room.character_id, room.character_name, overrides),
        )
