"""
Helper that builds a character's system prompt — used by bot/commands/talk.py and bot/commands/panel.py

No slash command lives in this file anymore — searching/selecting a character is done through
the "🔍 Search Character" button in the Main Bot UI panel instead (see bot/commands/panel.py),
per the agreement that regular users only interact via buttons.
"""
from __future__ import annotations

from bot.config import config

_LANGUAGE_INSTRUCTION = {
    "en": "Reply in English only.",
    "th": "ตอบเป็นภาษาไทยเท่านั้น",  # Thai path is currently disabled (see config.speech_language), not removed
}


def build_character_system_prompt(name: str, personality_summary: str) -> str:
    lang_instruction = _LANGUAGE_INSTRUCTION.get(config.speech_language, _LANGUAGE_INSTRUCTION["en"])
    return (
        f"You are {name}. Always respond in character. "
        f"Personality/context: {personality_summary}\n"
        f"{lang_instruction} "
        "Keep replies very short — 1-2 sentences max (~20 words), natural conversational tone. "
        "Never explain that you are an AI. "
        "(Replies are converted to speech on a CPU machine — the shorter, the faster the reply is heard.)"
    )
