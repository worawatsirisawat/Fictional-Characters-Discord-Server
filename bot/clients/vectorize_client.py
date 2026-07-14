"""
Cloudflare Vectorize client — semantic search to find a character from what the user typed.
Uses Cloudflare Workers AI (@cf/baai/bge-base-en-v1.5) to build embeddings, then queries the
Vectorize index (pre-populated by data-pipeline/embed_and_index.py)
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional, TypedDict

import httpx

from bot.config import config

logger = logging.getLogger(__name__)

_CF_API_BASE = "https://api.cloudflare.com/client/v4"
# 60s (not the original 20s) — the 20s timeout was fine for the small single-vector queries
# (embed_text, find_character) this client mostly does, but upsert_vectors can be asked to push
# a large batch at once (e.g. indexing a long article via /upload_character_info produces up to
# ~400 chunks = ~400 vectors in one request), and Cloudflare can take longer than 20s to ingest
# a big batch like that — this was hit for real (httpx.ReadTimeout on a long "Verity" article).
# See also _UPSERT_BATCH_SIZE below, which avoids sending one huge request in the first place.
_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
# Vectors per upsert request — splitting a large batch into several smaller requests instead of
# one huge one both keeps each individual request comfortably under the timeout and means a
# transient failure only has to retry/redo a small slice of the data instead of the whole thing.
_UPSERT_BATCH_SIZE = 100


def slugify(name: str) -> str:
    """Short, unique id derived from a character's name — shared by both vectorize_client.py
    and character_fetcher.py (previously duplicated in both places, now consolidated here)
    so that the character_id computed from the same name matches exactly everywhere in the
    system (search / upload text / upload voice).
    """
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "character"

# Shared client — previously created fresh inside embed_text() and find_character() (2x per
# search). Uses a single singleton for connection pooling so the TLS handshake to Cloudflare
# gets reused.
_client = httpx.AsyncClient(timeout=_TIMEOUT)


class CharacterMatch(TypedDict):
    character_id: str
    name: str
    source_title: str
    personality_summary: str
    score: float


def _headers() -> dict:
    return {"Authorization": f"Bearer {config.cf_api_token}"}


async def embed_text(text: str) -> list[float]:
    url = f"{_CF_API_BASE}/accounts/{config.cf_account_id}/ai/run/{config.cf_embedding_model}"
    resp = await _client.post(url, headers=_headers(), json={"text": [text]})
    resp.raise_for_status()
    data = resp.json()
    return data["result"]["data"][0]


async def get_character_by_id(character_id: str) -> Optional[CharacterMatch]:
    """Look up a record directly by character_id (Vectorize vector ID), no embedding
    similarity involved at all — always tried first as a fast path in find_character(),
    because embedding similarity for a short query (e.g. just the name "Verity") may not
    clear the threshold against the main vector, which is embedded from a longer
    "name + source_title + summary" string (this was a real bug found during testing —
    uploading data manually and then searching the exact same name again reported "not
    found" even though the data was already in the database). If the user searches with a
    name that matches the slug of a character that was already indexed (via
    /upload_character_info or auto-fetch), it's found immediately without depending on
    embedding accuracy at all.
    """
    url = (
        f"{_CF_API_BASE}/accounts/{config.cf_account_id}"
        f"/vectorize/v2/indexes/{config.cf_vectorize_index}/get_by_ids"
    )
    try:
        resp = await _client.post(url, headers=_headers(), json={"ids": [character_id]})
        resp.raise_for_status()
        vectors = resp.json().get("result", [])
    except Exception:
        logger.exception("get_character_by_id failed (character_id=%s) — falling back to embedding search", character_id)
        return None

    if not vectors:
        return None
    meta = vectors[0].get("metadata", {})
    if meta.get("type", "character") != "character":
        return None
    return CharacterMatch(
        character_id=meta.get("character_id", character_id),
        name=meta.get("name", ""),
        source_title=meta.get("source_title", ""),
        personality_summary=meta.get("personality_summary", ""),
        score=1.0,
    )


async def find_character(query: str, top_k: int = 5) -> Optional[CharacterMatch]:
    """Look up a character's main record (type="character") — skips lore_chunk records that
    now live in the same index (from character_fetcher.py); topK=5 guards against a chunk
    happening to score higher than the character's own main record. Old records with no
    "type" field (from the original data-pipeline/embed_and_index.py) are always treated as
    "character" for backward compatibility.

    First always tries an exact-ID lookup (get_character_by_id from the slugified query) in
    case the user typed a name that exactly matches an already-indexed character — no
    dependence on embedding accuracy at all. Falls back to normal semantic search if that
    doesn't find anything.

    Important: Vectorize always returns the "closest" match no matter how close it actually
    is — without a score-vs-threshold check, once the database has just one character (e.g.
    Jax), searching for anything unrelated at all (e.g. "Verity") would incorrectly return
    Jax every time (this bug was actually hit during testing). Must check the score against
    config.cf_character_match_threshold — below that, treat it as "not found" and fall back
    to fetch_and_index_character (auto-fetch from Wikipedia/Fandom) instead.
    """
    exact = await get_character_by_id(slugify(query))
    if exact is not None:
        return exact

    vector = await embed_text(query)
    url = (
        f"{_CF_API_BASE}/accounts/{config.cf_account_id}"
        f"/vectorize/v2/indexes/{config.cf_vectorize_index}/query"
    )
    resp = await _client.post(
        url,
        headers=_headers(),
        json={"vector": vector, "topK": top_k, "returnMetadata": "all"},
    )
    resp.raise_for_status()
    matches = resp.json().get("result", {}).get("matches", [])
    for m in matches:
        meta = m.get("metadata", {})
        if meta.get("type", "character") != "character":
            continue
        score = m.get("score", 0.0)
        if score < config.cf_character_match_threshold:
            logger.info(
                "find_character: best match (%s) score=%.3f is below threshold=%.3f — "
                "treating as not found, not the character actually being searched for",
                meta.get("name", "?"), score, config.cf_character_match_threshold,
            )
            return None
        return CharacterMatch(
            character_id=meta.get("character_id", m.get("id", "")),
            name=meta.get("name", ""),
            source_title=meta.get("source_title", ""),
            personality_summary=meta.get("personality_summary", ""),
            score=score,
        )
    return None


async def upsert_vectors(vectors: list[dict]) -> None:
    """Used by character_fetcher.py when auto-fetching/indexing a new character — uploads
    several records at once (the character's main record + various lore chunks) into the same
    Vectorize index. Sent in batches of _UPSERT_BATCH_SIZE rather than one single request, since
    a character with a lot of source text can produce hundreds of chunks/vectors, and one huge
    request is both more likely to hit a timeout and, if it does fail, loses all of the work
    instead of just one batch's worth.
    """
    url = (
        f"{_CF_API_BASE}/accounts/{config.cf_account_id}"
        f"/vectorize/v2/indexes/{config.cf_vectorize_index}/upsert"
    )
    for start in range(0, len(vectors), _UPSERT_BATCH_SIZE):
        batch = vectors[start : start + _UPSERT_BATCH_SIZE]
        ndjson = "\n".join(json.dumps(v, ensure_ascii=False) for v in batch)
        resp = await _client.post(
            url,
            headers={**_headers(), "Content-Type": "application/x-ndjson"},
            content=ndjson,
        )
        resp.raise_for_status()


async def find_lore_chunks(character_id: str, query: str, top_k: int = 3) -> list[str]:
    """Fetches the lore chunks most relevant to the user's current question (per-question, not
    a fixed value for the whole session). Filters by character_id on the client side (not via
    Vectorize's query API metadata filter directly, since the syntax may change between
    versions — using a high topK and filtering locally is safer). Can return an empty list if
    this character has no lore chunks stored at all (e.g. characters prepared the old, manual way).
    """
    try:
        vector = await embed_text(query)
        url = (
            f"{_CF_API_BASE}/accounts/{config.cf_account_id}"
            f"/vectorize/v2/indexes/{config.cf_vectorize_index}/query"
        )
        resp = await _client.post(
            url,
            headers=_headers(),
            json={"vector": vector, "topK": 20, "returnMetadata": "all"},
        )
        resp.raise_for_status()
        matches = resp.json().get("result", {}).get("matches", [])
    except Exception:
        logger.exception("find_lore_chunks failed (character_id=%s) — skipping, doesn't affect the main conversation", character_id)
        return []

    chunks: list[str] = []
    for m in matches:
        meta = m.get("metadata", {})
        if meta.get("type") != "lore_chunk" or meta.get("character_id") != character_id:
            continue
        text = meta.get("chunk_text", "")
        if text:
            chunks.append(text)
        if len(chunks) >= top_k:
            break
    return chunks
