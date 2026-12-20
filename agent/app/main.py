"""Entry point of the agent app.

Phase 1: the web page, a /health check, the list of chat models and a plain
chat with the chosen model. Phase 2: the knowledge base (see knowledge.py).
Phase 3: answers from your documents with sources (see rag.py).
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import answer, knowledge, mcp_server, ollama_client, openai_api, whisper_client
from .auth import ApiKeyMiddleware
from .config import settings

STATIC_DIR = Path(__file__).parent / "static"

@asynccontextmanager
async def lifespan(_: FastAPI):
    # The MCP endpoint is a separate small app mounted below; its session manager must run
    # for as long as the main app does.
    async with mcp_server.session_manager.run():
        yield


app = FastAPI(title="Local AI Agent", version="0.3.0", lifespan=lifespan)
app.include_router(knowledge.router)   # phase 2: ingestion, sources, test search
app.include_router(openai_api.router)  # /v1/...: the same agent for apps that speak the OpenAI API
app.add_middleware(ApiKeyMiddleware)   # API_KEY in .env: every route except / and /health needs it


def _has_model(available: list[str], wanted: str) -> bool:
    """Ollama names models 'name:tag'; a name without a tag means ':latest'."""
    if ":" not in wanted:
        wanted = f"{wanted}:latest"
    return wanted in available


async def _check_ollama(client: httpx.AsyncClient) -> dict:
    try:
        resp = await client.get(f"{settings.ollama_url}/api/tags")
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        return {"ok": False, "error": str(exc) or type(exc).__name__}
    available = [m["name"] for m in resp.json().get("models", [])]
    models = {
        settings.chat_model: _has_model(available, settings.chat_model),
        settings.embed_model: _has_model(available, settings.embed_model),
    }
    return {"ok": True, "models": models, "all_models_ready": all(models.values())}


async def _check_qdrant(client: httpx.AsyncClient) -> dict:
    try:
        resp = await client.get(f"{settings.qdrant_url}/readyz")
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        return {"ok": False, "error": str(exc) or type(exc).__name__}
    return {"ok": True}


@app.get("/health")
async def health() -> JSONResponse:
    async with httpx.AsyncClient(timeout=3.0) as client:
        services = {
            "ollama": await _check_ollama(client),
            "qdrant": await _check_qdrant(client),
        }
    try:
        w = await whisper_client.health()
        services["whisper"] = {"ok": True, "gpu": w["cuda_devices"] > 0, "loaded": w["loaded"]}
    except Exception as exc:
        services["whisper"] = {"ok": False, "error": str(exc) or type(exc).__name__}
    ok = all(s["ok"] for s in services.values())
    return JSONResponse(
        {"status": "ok" if ok else "degraded", "services": services},
        status_code=200 if ok else 503,
    )


@app.get("/livez")
async def livez() -> dict:
    """Liveness: the process answers. Kubernetes restarts the container when this fails.
    Deliberately checks nothing else: a slow Ollama must not get the agent restarted."""
    return {"status": "ok"}


@app.get("/readyz")
async def readyz() -> JSONResponse:
    """Readiness: the agent can answer (Ollama and Qdrant reachable). While this fails,
    Kubernetes sends no traffic to the pod but does not restart it. Whisper is optional."""
    async with httpx.AsyncClient(timeout=3.0) as client:
        ollama, qdrant = await _check_ollama(client), await _check_qdrant(client)
    ok = ollama["ok"] and qdrant["ok"]
    return JSONResponse({"ready": ok, "ollama": ollama["ok"], "qdrant": qdrant["ok"]}, 200 if ok else 503)


@app.get("/api/models")
async def models() -> dict:
    """Chat models you can pick on the page; `default` comes from CHAT_MODEL."""
    try:
        available = await ollama_client.list_chat_models()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Cannot reach Ollama: {exc}") from exc
    return {"default": settings.chat_model, "models": available}


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]            # whole conversation; the last one is the new question
    think: bool | None = None          # None = model default; only used by thinking models
    # chat  = plain model (phase 1)
    # rag   = always search the documents first, then answer with sources (phase 3)
    # agent = the model decides which tools to use: search, calculator, clock... (phase 4)
    mode: Literal["chat", "rag", "agent"] = "rag"
    collection: str | None = None      # search only in one knowledge collection (None = all)


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    """Stream the answer as NDJSON: one JSON event per line, so the page can show it word by word.

    With use_knowledge the first event lists the sources found ({"type": "sources"}),
    then the answer follows, citing them as [1], [2]...
    """
    if not req.messages or req.messages[-1].role != "user":
        raise HTTPException(400, "The last message must be the user's question")
    history = [m.model_dump() for m in req.messages[:-1]]
    question = req.messages[-1].content

    async def lines():
        async for event in answer.events(req.mode, req.model, history, question, req.think, req.collection):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# MCP for other AI apps at http://localhost:8000/mcp (see mcp_server.py). Mounted last, at "/",
# so all the routes above are matched first and only /mcp reaches the MCP app.
app.mount("/", mcp_server.http_app)
