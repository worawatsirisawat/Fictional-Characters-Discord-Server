"""
Generate embeddings from characters/*.json files and upload them to Cloudflare Vectorize

Before running for the first time, you need to create the index first (one-time setup) via wrangler:
    wrangler vectorize create characters-index --dimensions=768 --metric=cosine

(768 is the dimension of @cf/baai/bge-base-en-v1.5. If you change the embedding model, update this number accordingly.)

Usage:
    export CF_ACCOUNT_ID=...
    export CF_API_TOKEN=...
    python embed_and_index.py --dir characters/
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import httpx

CF_API_BASE = "https://api.cloudflare.com/client/v4"
EMBEDDING_MODEL = os.environ.get("CF_EMBEDDING_MODEL", "@cf/baai/bge-base-en-v1.5")
VECTORIZE_INDEX = os.environ.get("CF_VECTORIZE_INDEX", "characters-index")


def embed_text(account_id: str, api_token: str, text: str) -> list[float]:
    url = f"{CF_API_BASE}/accounts/{account_id}/ai/run/{EMBEDDING_MODEL}"
    resp = httpx.post(
        url,
        headers={"Authorization": f"Bearer {api_token}"},
        json={"text": [text]},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()["result"]["data"][0]


def upsert_vectors(account_id: str, api_token: str, vectors: list[dict]) -> None:
    url = f"{CF_API_BASE}/accounts/{account_id}/vectorize/v2/indexes/{VECTORIZE_INDEX}/upsert"
    # Vectorize v2 upsert accepts NDJSON (one record per line)
    ndjson = "\n".join(json.dumps(v, ensure_ascii=False) for v in vectors)
    resp = httpx.post(
        url,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/x-ndjson",
        },
        content=ndjson,
        timeout=30.0,
    )
    resp.raise_for_status()
    print(resp.json())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="characters/", help="folder containing character *.json files")
    args = parser.parse_args()

    account_id = os.environ["CF_ACCOUNT_ID"]
    api_token = os.environ["CF_API_TOKEN"]

    vectors = []
    for path in glob.glob(os.path.join(args.dir, "*.json")):
        with open(path, encoding="utf-8") as f:
            char = json.load(f)

        search_text = f"{char['name']} {char['source_title']} {char.get('personality_summary', '')}"
        vector = embed_text(account_id, api_token, search_text)

        vectors.append({
            "id": char["character_id"],
            "values": vector,
            "metadata": {
                "character_id": char["character_id"],
                "name": char["name"],
                "source_title": char["source_title"],
                "personality_summary": char.get("personality_summary", ""),
            },
        })
        print(f"Preparing embedding: {char['name']} ({char['character_id']})")

    if vectors:
        upsert_vectors(account_id, api_token, vectors)
        print(f"Uploaded {len(vectors)} character(s) to Vectorize index '{VECTORIZE_INDEX}'")
    else:
        print("No character files found in the specified --dir")


if __name__ == "__main__":
    main()
