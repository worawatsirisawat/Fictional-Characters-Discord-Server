"""
Fandom scraper — fetches character data from a fandom.com wiki page
Intentionally kept narrow in scope: pass one URL per page you want, not an unbounded crawler.
(as specified in pre-development-plan.md item 3)

Usage:
    python scraper.py --url https://amazingdigitalcircus.fandom.com/wiki/Jax --out characters/jax.json --character-id jax
"""
from __future__ import annotations

import argparse
import json
import re

import httpx
from bs4 import BeautifulSoup


def scrape_character(url: str) -> dict:
    resp = httpx.get(url, timeout=20.0, headers={"User-Agent": "personal-project-scraper/0.1"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    title_el = soup.select_one("h1.page-header__title") or soup.select_one("h1")
    name = title_el.get_text(strip=True) if title_el else "Unknown"

    content = soup.select_one("div.mw-parser-output")
    paragraphs = []
    if content:
        for p in content.find_all("p", recursive=False):
            text = p.get_text(" ", strip=True)
            if text:
                paragraphs.append(text)

    full_text = "\n".join(paragraphs)
    # Trim to a reasonable size for use as context (not the entire wiki page)
    summary = full_text[:2000]
    summary = re.sub(r"\[\d+\]", "", summary)  # Strip citation markers like [1][2]

    return {
        "name": name,
        "source_url": url,
        "source_title": name,
        "raw_summary": summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="URL of the character's fandom.com page")
    parser.add_argument("--out", required=True, help="path of the JSON file to save")
    parser.add_argument("--character-id", required=True, help="short unique id, e.g. 'jax'")
    args = parser.parse_args()

    data = scrape_character(args.url)
    data["character_id"] = args.character_id

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Saved: {args.out}")
    print("*** Next step: open this file and write a short 'personality_summary' yourself ***")
    print("*** (raw_summary from the wiki is often too long/spoiler-heavy to send directly into a prompt) ***")


if __name__ == "__main__":
    main()
