"""
Fetch-on-demand character RAG — when looking up a character that isn't in the Vectorize
database at all yet, the system automatically fetches info from several sources, in order of
reliability:

  1. Wikipedia (via the Wikipedia-API wrapper — https://github.com/martin-majlis/Wikipedia-API)
     Always tried first, since it's a stable official API and there's no need to guess CSS
     selectors (unlike scraping raw HTML directly, which breaks easily if the page structure
     changes). But small characters/series (especially web series like The Amazing Digital
     Circus) often don't have a dedicated Wikipedia page.
  2. Fandom wiki (scraped directly) — fallback for when Wikipedia has no matching page. Well
     suited to characters from anime/cartoons/games/web series, which usually have a dedicated
     fan wiki that's much more detailed than Wikipedia.
  3. SCP Foundation wiki (scraped directly, only tried when the query looks like it's referring
     to an SCP) — this one is NOT a Fandom wiki, it's hosted on a completely different CMS
     called Wikidot (scp-wiki.wikidot.com). Fandom's cross-wiki search API only indexes
     Fandom-hosted wikis, so it can never find SCP articles no matter how the query is spelled —
     that's a real gap in coverage, not a bug in the search matching. See
     _try_scp_foundation() below for the dedicated Wikidot scraper that closes this gap.

Regardless of source, the content is split into small chunks by section, personality is
summarized with the LLM, and every chunk is embedded and stored in Vectorize — the next time
someone searches for the same character, it's found in the database immediately, no need to
fetch again.

No need to prepare a JSON file ahead of time like the old data-pipeline/scraper.py (that one is
still usable for cases where you want to prepare data by hand/review quality beforehand, but
this file means regular users no longer have to wait for that).

Limitation: the sources above only cover Wikipedia, Fandom, and the SCP Foundation wiki
specifically. Very small characters (e.g. from a YouTube video), OCs (original characters), or
characters from some other Wikidot wiki that isn't SCP, with no page on any of the 3 sources,
won't be found by any of them — in that case the user can paste the info themselves via the
optional "Character info (if not on a wiki)" field in the search modal (see
index_character_from_text below, called from bot/commands/panel.py), which skips the online
lookup entirely and uses the user-provided text directly.
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Optional

import httpx
import wikipediaapi
from bs4 import BeautifulSoup

from bot.clients.llm_client import llm_client
from bot.clients.vectorize_client import CharacterMatch, embed_text, slugify, upsert_vectors

logger = logging.getLogger(__name__)

_FANDOM_SEARCH_URL = "https://www.fandom.com/api/v1/Search/CrossWiki"
_SCRAPE_TIMEOUT = httpx.Timeout(20.0, connect=10.0)
_MAX_CHUNK_CHARS = 800
# No hard cap is imposed here, as requested ("no character limit, only let Discord decide its
# limit") — Discord itself is meant to be the one limiting content length (string option 6000
# characters, attachments ~25MB), not us. A very high cap is set purely to stop embedding from
# running unreasonably long on a genuinely oversized file (not intended as a limit meant to
# constrain the user). 400 chunks * 800 characters = 320,000 characters, which already exceeds
# what a Discord string option or a normal file could realistically deliver anyway.
_MAX_CHUNKS = 400

# wikipediaapi is a sync library (uses requests internally) — create a single instance and reuse
# it, no need to recreate it every time (same pattern as the other httpx clients in this project).
_wiki = wikipediaapi.Wikipedia(user_agent="discord-voice-ai-bot/0.1 (personal project)", language="en")

# This file's old _slugify has been moved to vectorize_client.slugify() (shared in one place
# across the whole system so character_id matches exactly no matter where it's computed from —
# search/upload text/upload voice).
_slugify = slugify


async def _cross_wiki_search(client: httpx.AsyncClient, query: str) -> Optional[dict]:
    """Find which wiki/page matches the query, without knowing the URL ahead of time.
    The Fandom API's response shape can change (it's not a public API with clear versioning),
    so we try reading several possible keys and log thoroughly if no URL is found, for easy
    debugging.
    """
    try:
        resp = await client.get(
            _FANDOM_SEARCH_URL,
            params={"query": query, "limit": 5, "namespaces": 0, "lang": "en"},
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        logger.exception("Fandom cross-wiki search failed (query=%r)", query)
        return None

    items = data.get("items") or data.get("results") or []
    if not items:
        logger.info("Fandom cross-wiki search found no results for %r", query)
        return None

    best = items[0]
    logger.debug("Fandom cross-wiki search top result: %s", best)
    return best


def _resolve_page_url(item: dict) -> Optional[str]:
    url = item.get("url") or item.get("path") or item.get("relativeUrl")
    if not url:
        return None
    if url.startswith("http"):
        return url
    if url.startswith("//"):
        return "https:" + url
    host = item.get("hostName") or item.get("host") or item.get("wikiUrl") or ""
    host = host.replace("https://", "").replace("http://", "").rstrip("/")
    if not host:
        return None
    return f"https://{host}{url}"


def _fetch_wikipedia_sync(query: str) -> Optional[dict]:
    """Calls wikipediaapi directly (blocking, uses requests internally) — must be run via
    asyncio.to_thread or it will block the bot's entire event loop while waiting (same reason
    as the run_in_threadpool usage in local-gpu-service done earlier).
    """
    page = _wiki.page(query)
    if not page.exists():
        return None

    sections: list[dict] = []

    def walk(secs):
        for s in secs:
            text = (s.text or "").strip()
            if text:
                sections.append({"section": s.title, "text": text})
            walk(s.sections)

    walk(page.sections)
    if not sections and page.summary:
        sections.append({"section": "Overview", "text": page.summary.strip()})

    if not sections:
        return None

    return {"name": page.title, "sections": sections, "source_url": page.fullurl}


async def _fetch_wikipedia_page(query: str) -> Optional[dict]:
    try:
        return await asyncio.to_thread(_fetch_wikipedia_sync, query)
    except Exception:
        logger.exception("Wikipedia fetch failed (query=%r) — will try Fandom instead", query)
        return None


async def _scrape_fandom_page(client: httpx.AsyncClient, url: str) -> dict:
    """Scrapes the entire page (unlike the old data-pipeline/scraper.py, which only took the
    first 2000 characters) — splits it into sections by heading (h2/h3) so it can be chunked
    afterward, which makes searching for specific context (e.g. "Jax's friends") more accurate
    than using a single combined summary.
    """
    resp = await client.get(url, headers={"User-Agent": "personal-project-bot/0.1"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    title_el = soup.select_one("h1.page-header__title") or soup.select_one("h1")
    name = title_el.get_text(strip=True) if title_el else "Unknown"

    content = soup.select_one("div.mw-parser-output")
    sections: list[dict] = []
    current_section = "Overview"
    current_paras: list[str] = []

    def flush():
        text = " ".join(current_paras).strip()
        if text:
            sections.append({"section": current_section, "text": text})

    if content:
        for el in content.find_all(["h2", "h3", "p"], recursive=False):
            if el.name in ("h2", "h3"):
                flush()
                heading = el.get_text(strip=True)
                current_section = heading or current_section
                current_paras = []
            else:
                text = el.get_text(" ", strip=True)
                if text:
                    current_paras.append(text)
        flush()

    return {"name": name, "sections": sections}


_SCP_NUMBER_RE = re.compile(r"scp[\s\-]?(\d{1,4})", re.IGNORECASE)


def _guess_scp_url(query: str) -> Optional[str]:
    """SCP Foundation article URLs follow a fixed, predictable pattern (scp-wiki.wikidot.com/
    scp-XXX, zero-padded to at least 3 digits) — unlike Fandom, there's no reliable public
    cross-wiki search API for Wikidot, so instead of searching, the SCP number is extracted
    directly from the query text and the URL is guessed. Only returns a URL if the query
    actually looks like it's referring to an SCP (contains "SCP" followed by a number) — for
    anything else, returns None so this path is skipped entirely and doesn't waste a request.
    """
    m = _SCP_NUMBER_RE.search(query)
    if not m:
        return None
    number = int(m.group(1))
    padded = f"{number:03d}" if number < 1000 else str(number)
    return f"https://scp-wiki.wikidot.com/scp-{padded}"


async def _scrape_wikidot_page(client: httpx.AsyncClient, url: str) -> Optional[dict]:
    """Scrapes a Wikidot-hosted page (used for the SCP Foundation wiki, and would also work for
    other Wikidot wikis given a direct URL). Wikidot's standard template always renders the
    title in div#page-title and the article body in div#page-content — this has been Wikidot's
    stable layout for years across every wiki it hosts, unlike Fandom/MediaWiki's structure
    which can vary more by wiki theme.

    Returns None (instead of raising) if the page doesn't exist — Wikidot returns a real page
    for missing articles too (not always a clean 404), so an empty/near-empty #page-content is
    also treated as "not found" rather than indexing a blank character.
    """
    resp = await client.get(url, headers={"User-Agent": "personal-project-bot/0.1"})
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    title_el = soup.select_one("div#page-title")
    name = title_el.get_text(strip=True) if title_el else None

    content = soup.select_one("div#page-content")
    if content is None:
        return None

    # Strip elements that aren't actual article prose before extracting text — Wikidot pages
    # commonly embed rating widgets, collapsible "hidden" blocks, and footnote markers inline
    # inside #page-content, which would otherwise pollute the chunked text with UI noise.
    for junk in content.select(".creditRate, .rate-box, .footnotes-footer, sup.footnoteref"):
        junk.decompose()

    sections: list[dict] = []
    current_section = "Overview"
    current_paras: list[str] = []

    def flush():
        text = " ".join(current_paras).strip()
        if text:
            sections.append({"section": current_section, "text": text})

    for el in content.find_all(["h1", "h2", "h3", "p"]):
        if el.name in ("h1", "h2", "h3"):
            flush()
            heading = el.get_text(strip=True)
            current_section = heading or current_section
            current_paras = []
        else:
            text = el.get_text(" ", strip=True)
            if text:
                current_paras.append(text)
    flush()

    if not sections:
        return None  # empty #page-content — most likely a non-existent SCP number

    if not name:
        # fall back to deriving a name straight from the URL slug if div#page-title was empty
        # (some Wikidot themes leave it blank and rely on the browser tab title instead)
        slug = url.rstrip("/").rsplit("/", 1)[-1]
        name = slug.replace("-", " ").upper()

    return {"name": name, "sections": sections}


async def _try_scp_foundation(client: httpx.AsyncClient, query: str) -> Optional[tuple[dict, str]]:
    """Only attempted when the query text itself references an SCP number — returns
    (page, page_url) on success, or None if the query isn't SCP-shaped or the guessed page
    doesn't exist (e.g. the number doesn't correspond to a real, published SCP).
    """
    url = _guess_scp_url(query)
    if url is None:
        return None
    try:
        page = await _scrape_wikidot_page(client, url)
    except Exception:
        logger.exception("Scraping SCP Foundation page failed: %s", url)
        return None
    if page is None:
        logger.info("SCP Foundation page not found at guessed URL %s (query=%r)", url, query)
        return None
    return page, url


def _chunk_sections(sections: list[dict]) -> list[dict]:
    chunks: list[dict] = []
    for sec in sections:
        text = re.sub(r"\[\d+\]", "", sec["text"]).strip()  # strip citation markers [1][2]
        if not text:
            continue
        if len(text) <= _MAX_CHUNK_CHARS:
            chunks.append({"section": sec["section"], "text": text})
        else:
            start = 0
            while start < len(text):
                end = min(start + _MAX_CHUNK_CHARS, len(text))
                # try to cut at the end of a sentence, avoid cutting mid-word/mid-sentence if possible
                period = text.rfind(". ", start, end)
                if period != -1 and period > start + 200:
                    end = period + 1
                chunks.append({"section": sec["section"], "text": text[start:end].strip()})
                start = end
        if len(chunks) >= _MAX_CHUNKS:
            break
    return chunks[:_MAX_CHUNKS]


async def _summarize_personality(name: str, chunks: list[dict]) -> str:
    """Summarizes personality briefly using the LLM instead of requiring a human to write it
    (the old scraper.py required doing this by hand). Stored as the main personality_summary
    (shown when a search hits + used as the initial fallback context).
    """
    combined = "\n".join(f"[{c['section']}] {c['text']}" for c in chunks[:6])[:4000]
    system = (
        "Summarize a fictional character's personality, tone of speech, and defining traits "
        "in 1-2 short sentences based on the wiki text below. Focus on personality and speaking "
        "style, not plot summary. Answer in English."
    )
    user = f"Character: {name}\n\nWiki info:\n{combined}"
    try:
        summary = await llm_client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.3,
            max_tokens=150,
        )
        return summary.strip() or f"A character from {name}"
    except Exception:
        logger.exception("LLM personality summarization failed, using short fallback instead")
        return f"A character named {name}"


async def _index_chunks(
    name: str, source_title: str, source_url: Optional[str], chunks: list[dict], source_label: str
) -> CharacterMatch:
    """Shared helper — summarizes personality with the LLM + embeds every chunk + upserts into
    Vectorize. Used by both the auto-fetch path (Wikipedia/Fandom) and the path where the user
    types the info themselves.
    """
    character_id = _slugify(name)
    summary = await _summarize_personality(name, chunks)

    vectors = []
    main_vector = await embed_text(f"{name} {source_title} {summary}")
    vectors.append(
        {
            "id": character_id,
            "values": main_vector,
            "metadata": {
                "type": "character",
                "character_id": character_id,
                "name": name,
                "source_title": source_title,
                "personality_summary": summary,
                "source_url": source_url or "",
            },
        }
    )

    for i, chunk in enumerate(chunks):
        chunk_vector = await embed_text(f"{name}: {chunk['section']} — {chunk['text']}")
        vectors.append(
            {
                "id": f"{character_id}__chunk{i}",
                "values": chunk_vector,
                "metadata": {
                    "type": "lore_chunk",
                    "character_id": character_id,
                    "section": chunk["section"],
                    "chunk_text": chunk["text"][:1000],
                },
            }
        )

    await upsert_vectors(vectors)
    logger.info(
        "Index succeeded: %s (%s) — %d chunks from %s (%s)",
        name, character_id, len(chunks), source_label, source_url or "-",
    )

    return CharacterMatch(
        character_id=character_id,
        name=name,
        source_title=source_title,
        personality_summary=summary,
        score=1.0,
    )


def _chunk_plain_text(text: str) -> list[dict]:
    """Splits text the user typed themselves (no headings/sections like a wiki page) into
    chunks by paragraph. If there are no paragraphs at all (one long line), it still goes
    through _chunk_sections normally (split by length).
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text.strip()] if text.strip() else []
    sections = [{"section": "User-provided information", "text": p} for p in paragraphs]
    return _chunk_sections(sections)


async def index_character_from_text(name: str, raw_text: str) -> Optional[CharacterMatch]:
    """Used when the user pastes character info themselves into the optional field of the
    search modal (e.g. a small character from a YouTube video with neither a Wikipedia page nor
    a Fandom wiki). Skips online scraping/searching entirely and uses the provided text directly
    as the sole data source.
    """
    chunks = _chunk_plain_text(raw_text)
    if not chunks:
        return None
    return await _index_chunks(name, "Custom (user-provided information)", None, chunks, source_label="Manual")


async def fetch_and_index_character(query: str) -> Optional[CharacterMatch]:
    """Main function — called from panel.py when a search doesn't find a match in the database
    and the user hasn't pasted their own info. Tries, in order: Wikipedia (most stable) -> the
    Fandom wiki (scraped directly) -> the SCP Foundation wiki (scraped directly, only if the
    query looks SCP-shaped, since it's on a different platform Fandom's search can't reach).
    Returns None if none of the 3 sources have a match (the user must paste info themselves via
    the optional field in the modal instead).
    """
    page: Optional[dict] = None
    page_url: Optional[str] = None
    source_title: str = ""
    source_label = ""

    wiki_page = await _fetch_wikipedia_page(query)
    if wiki_page is not None:
        page = wiki_page
        page_url = wiki_page.get("source_url")
        source_title = "Wikipedia"
        source_label = "Wikipedia"
    else:
        async with httpx.AsyncClient(timeout=_SCRAPE_TIMEOUT) as client:
            item = await _cross_wiki_search(client, query)
            fandom_url = _resolve_page_url(item) if item is not None else None

            if fandom_url is not None:
                try:
                    page = await _scrape_fandom_page(client, fandom_url)
                    page_url = fandom_url
                    source_title = item.get("wikiTitle") or item.get("title") or page["name"]
                    source_label = "Fandom"
                except Exception:
                    logger.exception("Scraping Fandom page failed: %s", fandom_url)
                    page = None

            if page is None:
                scp_result = await _try_scp_foundation(client, query)
                if scp_result is not None:
                    page, page_url = scp_result
                    source_title = "SCP Foundation"
                    source_label = "SCP Foundation"

            if page is None:
                logger.info("Found no match on Wikipedia, Fandom, or the SCP Foundation wiki for query %r", query)
                return None

    name = page["name"]
    chunks = _chunk_sections(page["sections"])
    if not chunks:
        logger.warning("Scraping page %s succeeded but there was no content to chunk", page_url)
        return None

    return await _index_chunks(name, source_title, page_url, chunks, source_label)
