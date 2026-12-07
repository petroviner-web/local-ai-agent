"""Talking to the Qdrant vector database over its REST API.

A Qdrant "collection" is like a table. Each "point" in it has:
  id       - unique id (we derive it from the source and the chunk number)
  vector   - the embedding (1024 numbers for bge-m3)
  payload  - any JSON we want back with a search hit: the chunk text, file, page...

Distance "Cosine" means: two vectors are close when they point in the same
direction, i.e. the texts mean similar things.
"""

import httpx

from .config import settings

COLLECTION = settings.qdrant_collection


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=settings.qdrant_url, timeout=30.0)


async def ensure_collection() -> None:
    """Create the collection (and an index on source_id) the first time."""
    async with _client() as c:
        if (await c.get(f"/collections/{COLLECTION}/exists")).json()["result"]["exists"]:
            return
        (await c.put(
            f"/collections/{COLLECTION}",
            json={"vectors": {"size": settings.embed_dim, "distance": "Cosine"}},
        )).raise_for_status()
        # An index on source_id makes "delete all chunks of this file" fast.
        (await c.put(
            f"/collections/{COLLECTION}/index",
            json={"field_name": "source_id", "field_schema": "keyword"},
        )).raise_for_status()


async def upsert(points: list[dict]) -> None:
    """Insert or overwrite points: [{"id": ..., "vector": [...], "payload": {...}}]."""
    async with _client() as c:
        (await c.put(f"/collections/{COLLECTION}/points?wait=true", json={"points": points})).raise_for_status()


async def delete_source(source_id: str) -> None:
    """Remove every chunk that belongs to one source (file or URL)."""
    async with _client() as c:
        (await c.post(
            f"/collections/{COLLECTION}/points/delete?wait=true",
            json={"filter": {"must": [{"key": "source_id", "match": {"value": source_id}}]}},
        )).raise_for_status()


async def search(vector: list[float], limit: int = 5) -> list[dict]:
    """The `limit` chunks whose vectors are closest to the question's vector."""
    async with _client() as c:
        resp = await c.post(
            f"/collections/{COLLECTION}/points/query",
            json={"query": vector, "limit": limit, "with_payload": True},
        )
        resp.raise_for_status()
        return [{"score": p["score"], **p["payload"]} for p in resp.json()["result"]["points"]]


async def count() -> int:
    async with _client() as c:
        resp = await c.post(f"/collections/{COLLECTION}/points/count", json={"exact": True})
        return resp.json()["result"]["count"] if resp.status_code == 200 else 0
