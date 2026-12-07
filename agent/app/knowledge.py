"""HTTP endpoints for the knowledge base (phase 2).

  GET    /api/folders            folders you can ingest (inbox and projects)
  POST   /api/ingest/folder      ingest a folder or file           {"root": "projects", "path": "neon_rain"}
  POST   /api/ingest/upload      upload files into inbox/uploads and ingest them
  POST   /api/ingest/url         ingest a web page                 {"url": "https://..."}
  GET    /api/ingest/status      progress of the running / last job
  GET    /api/sources            what is indexed
  DELETE /api/sources/{id}       remove one source and its chunks
  GET    /api/search?q=...       test search: the closest chunks and their scores
"""

import re

from fastapi import APIRouter, HTTPException, UploadFile
from pydantic import BaseModel

from . import ingest, qdrant_store
from .config import settings
from .loaders import kind_of

router = APIRouter(prefix="/api")

MAX_UPLOAD_BYTES = 50_000_000


@router.get("/folders")
async def folders() -> dict:
    """Top-level folders of each root, so the page can offer them in a list."""
    result = {}
    for name, base in ingest.roots().items():
        if base.exists():
            result[name] = sorted(p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith("."))
        else:
            result[name] = None            # root not mounted
    return result


class FolderRequest(BaseModel):
    root: str
    path: str = ""


@router.post("/ingest/folder")
async def ingest_folder(req: FolderRequest) -> dict:
    try:
        files = ingest.start_folder(req.root, req.path)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"started": True, "files": files}


@router.post("/ingest/upload")
async def ingest_upload(files: list[UploadFile]) -> dict:
    target = settings.inbox_dir / "uploads"
    target.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        name = re.sub(r"[^\w.\- ]", "_", f.filename or "upload").strip() or "upload"
        data = await f.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"{name} is larger than 50 MB")
        if kind_of(target / name) is None:
            raise HTTPException(415, f"{name}: unsupported file type")
        (target / name).write_bytes(data)       # the file stays in data/inbox/uploads
        saved.append(target / name)
    try:
        ingest.start_files(saved, f"upload: {', '.join(p.name for p in saved)}")
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"started": True, "files": len(saved)}


class UrlRequest(BaseModel):
    url: str


@router.post("/ingest/url")
async def ingest_url(req: UrlRequest) -> dict:
    try:
        ingest.start_url(req.url.strip())
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"started": True}


@router.get("/ingest/status")
async def ingest_status() -> dict:
    return ingest.job


@router.get("/sources")
async def sources() -> dict:
    cat = ingest.load_catalogue()
    items = [{"id": sid, **info} for sid, info in cat.items()]
    items.sort(key=lambda s: s["ingested_at"], reverse=True)
    return {"sources": items, "total_chunks": await qdrant_store.count()}


@router.delete("/sources/{sid}")
async def delete_source(sid: str) -> dict:
    if not await ingest.remove_source(sid):
        raise HTTPException(404, "Unknown source")
    return {"deleted": sid}


@router.get("/search")
async def search(q: str, k: int = 5) -> dict:
    hits = await ingest.search(q, max(1, min(k, 20)))
    return {"query": q, "hits": hits}
