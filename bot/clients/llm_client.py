"""
LLM client — an abstraction layer so we're not locked to one provider (ADR-002)
Currently points at Groq (OpenAI-compatible, free tier), but the provider can be
switched just by changing LLM_BASE_URL / LLM_API_KEY / LLM_MODEL in the env, no
code changes required.
"""
from __future__ import annotations

import logging
from typing import Sequence

from openai import AsyncOpenAI

from bot.config import config

logger = logging.getLogger(__name__)


class LLMClient:
    """Central interface — if switching to a provider that isn't OpenAI-compatible
    (e.g. the Gemini SDK directly), write a new class with the same methods instead.
    """

    def __init__(self):
        self._client = AsyncOpenAI(
            base_url=config.llm_base_url,
            api_key=config.llm_api_key,
        )
        self._model = config.llm_model

    async def chat(self, messages: Sequence[dict], *, temperature: float = 0.8, max_tokens: int = 60) -> str:
        """messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]
        max_tokens is a hard cap on reply length (on top of what's asked for in the system
        prompt), because the longer the text, the longer TTS takes on CPU — the ~60 token
        default is enough for 1-2 short sentences.
        """
        try:
            resp = await self._client.chat.completions.create(
                model=self._model,
                messages=list(messages),
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        except Exception:
            logger.exception("LLM call failed (provider=%s model=%s)", config.llm_base_url, self._model)
            raise

    async def summarize(self, conversation_text: str, previous_summary: str = "") -> str:
        """Used for the rolling summary every N turns (see bot/memory/session.py)"""
        system = (
            "You are a conversation-summarizing assistant. Summarize the key points of the "
            "following conversation concisely. Preserve the character's personality, tone, and "
            "important points. Do not add any content that isn't actually there."
        )
        user = (
            f"Previous summary (if any):\n{previous_summary or '(none yet)'}\n\n"
            f"New portion of the conversation:\n{conversation_text}\n\n"
            "Please combine these into a single updated summary, no longer than 200 words."
        )
        return await self.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.3,
            max_tokens=300,  # summaries can be longer than normal replies since they're never spoken via TTS
        )


llm_client = LLMClient()
