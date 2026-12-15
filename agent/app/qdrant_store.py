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


_checked = False


async def ensure_collection() -> None:
    """Create the collection and its payload indexes the first time; upgrade older data once."""
    global _checked
    if _checked:
        return
    async with _client() as c:
        if not (await c.get(f"/collections/{COLLECTION}/exists")).json()["result"]["exists"]:
            (await c.put(
                f"/collections/{COLLECTION}",
                json={"vectors": {"size": settings.embed_dim, "distance": "Cosine"}},
            )).raise_for_status()
        # Payload indexes make filters fast: source_id for "delete all chunks of this file",
        # collection for "search only in the library". Creating an existing index is harmless.
        for field in ("source_id", "collection"):
            (await c.put(f"/collections/{COLLECTION}/index?wait=true",
                         json={"field_name": field, "field_schema": "keyword"})).raise_for_status()
        # Chunks indexed before collections existed have no label: they are the user's own files.
        (await c.post(
            f"/collections/{COLLECTION}/points/payload?wait=true",
            json={"payload": {"collection": settings.default_collection},
                  "filter": {"must": [{"is_empty": {"key": "collection"}}]}},
        )).raise_for_status()
    _checked = True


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


async def search(vector: list[float], limit: int = 5, collection: str | None = None) -> list[dict]:
    """The `limit` chunks whose vectors are closest to the question's vector.

    With `collection`, Qdrant applies the filter *during* the vector search (not afterwards),
    so you still get `limit` results, all from that collection."""
    body: dict = {"query": vector, "limit": limit, "with_payload": True}
    if collection:
        body["filter"] = {"must": [{"key": "collection", "match": {"value": collection}}]}
    async with _client() as c:
        resp = await c.post(f"/collections/{COLLECTION}/points/query", json=body)
        resp.raise_for_status()
        return [{"score": p["score"], **p["payload"]} for p in resp.json()["result"]["points"]]


async def count_by_collection() -> dict[str, int]:
    """Chunks per collection (Qdrant "facet" = group-by on an indexed payload field)."""
    async with _client() as c:
        resp = await c.post(f"/collections/{COLLECTION}/facet", json={"key": "collection", "exact": True})
        if resp.status_code != 200:
            return {}
        return {h["value"]: h["count"] for h in resp.json()["result"]["hits"]}


async def count() -> int:
    async with _client() as c:
        resp = await c.post(f"/collections/{COLLECTION}/points/count", json={"exact": True})
        return resp.json()["result"]["count"] if resp.status_code == 200 else 0
