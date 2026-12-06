"""Entry point of the agent app.

Phase 1 skeleton: it serves the web page and a /health endpoint that checks
whether Ollama and Qdrant are reachable and whether the configured models are
downloaded. Ingestion, retrieval and chat are added in later phases.
"""

from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from .config import settings

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Local AI Agent", version="0.1.0")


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
    ok = all(s["ok"] for s in services.values())
    return JSONResponse(
        {"status": "ok" if ok else "degraded", "services": services},
        status_code=200 if ok else 503,
    )


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
