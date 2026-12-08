"""Small wrapper around the Ollama HTTP API.

We use plain HTTP (httpx) instead of an SDK so every request is visible:
  GET  /api/tags  -> which models are downloaded
  POST /api/show  -> details of one model (capabilities: completion, embedding, thinking, tools)
  POST /api/chat  -> generate an answer; with stream=true Ollama sends one JSON object per line
"""

import asyncio
import json
from collections.abc import AsyncIterator

import httpx

from .config import settings


async def list_chat_models() -> list[dict]:
    """Downloaded models that can chat (embedding-only models such as bge-m3 are left out)."""
    async with httpx.AsyncClient(base_url=settings.ollama_url, timeout=10.0) as client:
        tags = (await client.get("/api/tags")).raise_for_status().json()
        models = []
        for m in tags.get("models", []):
            info = (await client.post("/api/show", json={"model": m["name"]})).raise_for_status().json()
            caps = info.get("capabilities", [])
            if "completion" not in caps:
                continue
            models.append(
                {
                    "name": m["name"],
                    "size_gb": round(m.get("size", 0) / 1e9, 1),
                    "parameters": m.get("details", {}).get("parameter_size", ""),
                    "thinking": "thinking" in caps,
                }
            )
    return sorted(models, key=lambda x: x["name"])


async def unload_all() -> list[str]:
    """Ask Ollama to free every loaded model (keep_alive = 0) and wait until the GPU memory is free.
    Used before Whisper needs the GPU; Ollama reloads a model by itself when it is next used."""
    async with httpx.AsyncClient(base_url=settings.ollama_url, timeout=httpx.Timeout(10.0, read=120.0)) as client:
        loaded = [m["name"] for m in (await client.get("/api/ps")).json().get("models", [])]
        for name in loaded:
            r = await client.post("/api/generate", json={"model": name, "keep_alive": 0})
            if r.status_code != 200:     # embedding-only models do not "generate"
                await client.post("/api/embed", json={"model": name, "input": "", "keep_alive": 0})
        for _ in range(60):              # unloading takes a moment
            if not (await client.get("/api/ps")).json().get("models"):
                break
            await asyncio.sleep(0.5)
    return loaded


async def embed(texts: list[str]) -> list[list[float]]:
    """Turn texts into vectors with the embedding model (POST /api/embed)."""
    # Long timeout: the first call may have to load the model into GPU memory.
    async with httpx.AsyncClient(base_url=settings.ollama_url, timeout=httpx.Timeout(10.0, read=300.0)) as client:
        # The same options on every call: different options would make Ollama reload the model.
        payload = {"model": settings.embed_model, "input": texts, "options": {"num_batch": settings.embed_num_batch}}
        resp = await client.post("/api/embed", json=payload)
        resp.raise_for_status()
        return resp.json()["embeddings"]


async def chat_stream(
    model: str, messages: list[dict], think: bool | None, tools: list[dict] | None = None
) -> AsyncIterator[dict]:
    """Stream an answer as small events: {"type": "thinking"|"content"|"tool_calls"|"done"|"error", ...}."""
    payload: dict = {"model": model, "messages": messages, "stream": True}
    if tools:
        payload["tools"] = tools                 # JSON Schema descriptions of the functions it may call
    if settings.chat_gpu_layers >= 0:
        # Leave room on the GPU for the embedding model (see config.py).
        payload["options"] = {"num_gpu": settings.chat_gpu_layers}
    if think is not None:
        # Only sent for models that support thinking; others reject the option.
        payload["think"] = think

    # No read timeout: a long answer on a small GPU can take minutes.
    timeout = httpx.Timeout(10.0, read=None)
    try:
        async with httpx.AsyncClient(base_url=settings.ollama_url, timeout=timeout) as client:
            async with client.stream("POST", "/api/chat", json=payload) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode(errors="replace")
                    yield {"type": "error", "text": f"Ollama {resp.status_code}: {body}"}
                    return
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        yield {"type": "error", "text": chunk["error"]}
                        return
                    msg = chunk.get("message", {})
                    if msg.get("thinking"):
                        yield {"type": "thinking", "text": msg["thinking"]}
                    if msg.get("content"):
                        yield {"type": "content", "text": msg["content"]}
                    if msg.get("tool_calls"):
                        # The model asks us to run tools: [{"function": {"name": ..., "arguments": {...}}}]
                        yield {"type": "tool_calls", "calls": msg["tool_calls"]}
                    if chunk.get("done"):
                        tokens = chunk.get("eval_count", 0)
                        seconds = chunk.get("eval_duration", 0) / 1e9
                        yield {
                            "type": "done",
                            "tokens": tokens,
                            "seconds": round(seconds, 1),
                            "tokens_per_second": round(tokens / seconds, 1) if seconds else None,
                        }
    except httpx.HTTPError as exc:
        yield {"type": "error", "text": f"Cannot reach Ollama: {exc}"}
