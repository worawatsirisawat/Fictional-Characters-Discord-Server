"""
RoomSession — a session tied to a "voice room" (voice_channel_id) instead of to a single
user, unlike the old SessionMemory (bot/memory/session.py, now unused) — because the new UI
(bot/commands/panel.py) has everyone in the room talking to the same character together,
controlled through shared buttons rather than per-person.

Also keeps summary data around to export as a Dataset for future AI finetuning
(see export_finetune_data).
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field

from bot.clients.llm_client import llm_client
from bot.config import config

logger = logging.getLogger(__name__)


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    text: str
    ts: float = field(default_factory=time.time)


@dataclass
class RoomSession:
    room_id: int  # = voice_channel_id of the room that was created
    guild_id: int
    creator_id: int  # the user who clicked "Start New Session" — the only one (besides Admins) who can End Session

    room_name: str = ""
    max_users: int | None = None

    character_id: str = ""
    character_name: str = ""
    character_detail: str = ""  # personality_summary from the search — kept around for export
    custom_reference_audio: bool = False

    turns: list[Turn] = field(default_factory=list)
    summary: str = ""
    _turns_since_summary: int = 0

    # The cancel button (_CancelView) is always on by default now — there's no separate
    # /interrupt toggle anymore (fewer buttons/commands as agreed — leaving it on only
    # helps reduce effective wait time, no downside).
    interrupt_enabled: bool = True
    listening_active: bool = False  # Voice mode: continuously listening for speech (see bot/commands/talk.py::_listen_loop)
    text_mode_active: bool = False  # Text mode: reads messages typed in the voice room's chat in real time
    # (no more opening a modal each time — you can type directly in the room chat, see on_message in bot/main.py)
    _active_task: object = None  # asyncio.Task for the turn currently being generated
    _listen_task: object = None  # asyncio.Task for _listen_loop (continuous listening)

    created_at: float = field(default_factory=time.time)
    pause_count: int = 0  # counts how many times Pause was pressed (kept for export/analysis)
    peak_user_count: int = 0  # highest number of people ever in this room at once (bots excluded)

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
        recent_unsummarized = self.turns[-(config.summarize_every_n_turns * 2):]
        for t in recent_unsummarized:
            role = "assistant" if t.role == "assistant" else "user"
            messages.append({"role": role, "content": t.text})
        return messages

    def dump_to_txt(self) -> str:
        """Write the raw transcript to a .txt file (for the user to read/attach) — returns the path"""
        os.makedirs(config.memory_dump_dir, exist_ok=True)
        filename = f"room_{self.room_id}_{int(time.time())}.txt"
        path = os.path.join(config.memory_dump_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"Room: {self.room_name} (room_id={self.room_id})\n")
            f.write(f"Character: {self.character_name} ({self.character_id})\n")
            f.write(f"Latest memory summary:\n{self.summary}\n\n")
            f.write("=== Raw conversation (recent) ===\n")
            for t in self.turns[-(config.summarize_every_n_turns * 2):]:
                f.write(f"[{t.role}] {t.text}\n")
        return path

    async def _extract_topics(self) -> tuple[str, list[str]]:
        """Calls the LLM to summarize a Main Topic (1 sentence) + Sub Topics (several sentences)
        from the whole conversation. Used in export_finetune_data — if the conversation is empty
        or the LLM output can't be parsed, returns empty values instead of throwing.
        """
        if not self.turns:
            return "", []
        convo_text = "\n".join(f"{t.role}: {t.text}" for t in self.turns[-40:])
        prompt = (
            "From this conversation, summarize into 2 parts:\n"
            "1) Main Topic: the main subject of the conversation, 1 sentence\n"
            "2) Sub Topics: sub-topics discussed, up to 5 items, each a short single sentence\n"
            'Respond in JSON only, no other text, format: {"main_topic": "...", "sub_topics": ["...", "..."]}\n\n'
            f"Conversation:\n{convo_text}"
        )
        try:
            raw = await llm_client.chat([{"role": "user", "content": prompt}], temperature=0.2, max_tokens=250)
            data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
            return data.get("main_topic", ""), data.get("sub_topics", [])
        except Exception:
            logger.exception("Topic extraction failed (non-fatal, export continues with empty topics)")
            return "", []

    async def export_finetune_data(self) -> str:
        """Writes a JSON file summarizing this session to config.session_log_dir, for building
        a finetune Dataset in the future — called when Export Session or End Session is pressed,
        returns the file path.
        """
        main_topic, sub_topics = await self._extract_topics()
        os.makedirs(config.session_log_dir, exist_ok=True)
        duration_sec = int(time.time() - self.created_at)
        record = {
            "character_name": self.character_name,
            "character_detail": self.character_detail,
            "main_topic_sentence": main_topic,
            "sub_topic_sentences": sub_topics,
            "session_time_seconds": duration_sec,
            "session_started_at": self.created_at,
            "user_pause_count": self.pause_count,
            "max_user_in_vc_count": self.peak_user_count,
            "turn_count": len(self.turns),
        }
        filename = f"session_{self.room_id}_{int(self.created_at)}.json"
        path = os.path.join(config.session_log_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        return path


class RoomStore:
    """Holds one RoomSession per voice room (voice_channel_id) in RAM"""

    def __init__(self):
        self._rooms: dict[int, RoomSession] = {}

    def create(self, room_id: int, guild_id: int, creator_id: int, **kwargs) -> RoomSession:
        room = RoomSession(room_id=room_id, guild_id=guild_id, creator_id=creator_id, **kwargs)
        self._rooms[room_id] = room
        return room

    def get(self, room_id: int) -> RoomSession | None:
        return self._rooms.get(room_id)

    def get_by_user_voice(self, user) -> RoomSession | None:
        """Find the room the given user is currently connected to in voice (used by /upload_voice)"""
        if user.voice is None or user.voice.channel is None:
            return None
        return self._rooms.get(user.voice.channel.id)

    def pop(self, room_id: int) -> RoomSession | None:
        return self._rooms.pop(room_id, None)

    def update_peak(self, room_id: int, current_count: int) -> None:
        room = self._rooms.get(room_id)
        if room is not None:
            room.peak_user_count = max(room.peak_user_count, current_count)


room_store = RoomStore()
