"""
Session memory — rolling summary every N turns (default 5, configurable via env)
Kept in RAM during the session and dumped to .txt when leaving the room/being kicked
(see the ADR/system-design doc — Phase 1 doesn't sync to Cloudflare KV as a checkpoint yet,
can be added later if we want to protect against losing memory on a bot restart)

NOTE: this is the older per-user session model, superseded by bot/memory/room.py
(RoomSession, which is keyed by voice room instead of by user). Kept here unused/for
reference rather than deleted.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from bot.clients.llm_client import llm_client
from bot.config import config


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    text: str
    ts: float = field(default_factory=time.time)


@dataclass
class SessionMemory:
    guild_id: int
    user_id: int
    character_id: str = ""
    character_name: str = ""
    turns: list[Turn] = field(default_factory=list)
    summary: str = ""
    _turns_since_summary: int = 0

    # Session/room fields (see bot/commands/session.py)
    voice_channel_id: int | None = None
    max_users: int | None = None
    custom_reference_audio: bool = False  # True if the user uploaded their own voice (see character_id = "custom_...")

    # Interrupt (see bot/commands/talk.py) — can be toggled per session
    interrupt_enabled: bool = False
    _active_task: object = None  # asyncio.Task for the generation currently running (used to cancel on interrupt)

    # Play/Stop continuous listening (see SessionControlView, bot/commands/talk.py)
    listening_active: bool = False  # True while Play is held down (until Stop/Exit is pressed)
    _listen_task: object = None  # asyncio.Task for _listen_loop (cancelled on Stop/Exit)

    async def add_turn(self, role: str, text: str) -> None:
        self.turns.append(Turn(role=role, text=text))
        if role == "assistant":
            self._turns_since_summary += 1
            if self._turns_since_summary >= config.summarize_every_n_turns:
                await self._summarize()

    async def _summarize(self) -> None:
        recent = self.turns[-(config.summarize_every_n_turns * 2):]
        convo_text = "\n".join(f"{t.role}: {t.text}" for t in recent)
        self.summary = await llm_client.summarize(convo_text, previous_summary=self.summary)
        self._turns_since_summary = 0

    def build_prompt_messages(self, character_system_prompt: str) -> list[dict]:
        messages = [{"role": "system", "content": character_system_prompt}]
        if self.summary:
            messages.append({
                "role": "system",
                "content": f"Summary of the conversation so far (use as memory, don't reference it directly):\n{self.summary}",
            })
        # Append the most recent, not-yet-summarized turns to keep context from getting too long
        recent_unsummarized = self.turns[-(config.summarize_every_n_turns * 2):]
        for t in recent_unsummarized:
            role = "assistant" if t.role == "assistant" else "user"
            messages.append({"role": role, "content": t.text})
        return messages

    def dump_to_txt(self) -> str:
        """Called when kicked/leaving the room — returns the path of the file written"""
        os.makedirs(config.memory_dump_dir, exist_ok=True)
        filename = f"memory_{self.guild_id}_{self.user_id}_{int(time.time())}.txt"
        path = os.path.join(config.memory_dump_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"Character: {self.character_name} ({self.character_id})\n")
            f.write(f"Latest memory summary:\n{self.summary}\n\n")
            f.write("=== Raw conversation (recent) ===\n")
            for t in self.turns[-(config.summarize_every_n_turns * 2):]:
                f.write(f"[{t.role}] {t.text}\n")
        return path


class SessionStore:
    """Holds one session per (guild_id, user_id) in RAM"""

    def __init__(self):
        self._sessions: dict[tuple[int, int], SessionMemory] = {}

    def get_or_create(self, guild_id: int, user_id: int) -> SessionMemory:
        key = (guild_id, user_id)
        if key not in self._sessions:
            self._sessions[key] = SessionMemory(
                guild_id=guild_id,
                user_id=user_id,
                interrupt_enabled=config.interrupt_default_enabled,
            )
        return self._sessions[key]

    def pop(self, guild_id: int, user_id: int) -> SessionMemory | None:
        return self._sessions.pop((guild_id, user_id), None)


session_store = SessionStore()
