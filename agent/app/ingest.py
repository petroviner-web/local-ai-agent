"""Ingestion: file or URL -> chunks -> embeddings -> Qdrant.

Pipeline for one source:
  1. load      read the file / page and split it into chunks (loaders.py, chunking.py)
  2. embed     turn every chunk into a 1024-number vector with bge-m3 (Ollama)
  3. store     save vector + text + location in Qdrant
  4. catalogue remember what was indexed in data/state/sources.json

Re-running is cheap: a file whose content hash has not changed is skipped. A
changed file has its old chunks deleted first, so nothing stale stays behind.

Big folders take minutes, so ingestion runs as a background job and the page
polls /api/ingest/status for progress.
"""

import asyncio
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

from . import ollama_client, qdrant_store
from .config import settings
from .loaders import SKIP_DIRS, Document, kind_of, load_file, load_media, load_url

MAX_FILES_PER_JOB = 3000

# ---------------------------------------------------------------- catalogue

def source_id(source: str) -> str:
    return hashlib.sha1(source.encode(), usedforsecurity=False).hexdigest()[:16]   # an ID, not a password hash


def load_catalogue() -> dict:
    if settings.state_file.exists():
        return json.loads(settings.state_file.read_text(encoding="utf-8"))
    return {}


def save_catalogue(cat: dict) -> None:
    settings.state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = settings.state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(cat, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(settings.state_file)       # write-then-rename: never a half-written file


# ---------------------------------------------------------------- roots

def roots() -> dict[str, Path]:
    """Folders the agent may read: your inbox and (read-only) your projects."""
    return {"inbox": settings.inbox_dir, "projects": settings.projects_dir}


def resolve(root: str, rel: str = "") -> Path:
    """Turn ("projects", "neon_rain") into a real path, refusing anything outside the root."""
    base = roots().get(root)
    if base is None:
        raise ValueError(f"Unknown folder root: {root}")
    path = (base / rel).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("Path leaves the allowed folder")
    return path


def list_files(folder: Path) -> list[Path]:
    """Supported files under a folder, skipping dependency/build folders and secrets."""
    found = []
    for dirpath, dirnames, filenames in os.walk(folder):
        # A folder with a ".noindex" file in it is private: skip it and everything below.
        if ".noindex" in filenames:
            dirnames[:] = []
            continue
        # Prune in place so os.walk never even enters node_modules, .git, build...
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if kind_of(path):
                found.append(path)
    return found


def _file_hash(path: Path) -> str:
    """SHA-256 read in pieces: a 2 GB video must not be loaded into memory at once."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_name(path: Path) -> str:
    """'inbox/report.pdf' or 'projects/neon_rain/main.gd': readable and stable."""
    for name, base in roots().items():
        try:
            return f"{name}/{path.resolve().relative_to(base.resolve()).as_posix()}"
        except ValueError:
            continue
    return path.as_posix()


# ---------------------------------------------------------------- one source

async def store_document(doc: Document, content_hash: str, cat: dict) -> int:
    """Embed and store one loaded document; returns the number of chunks."""
    sid = source_id(doc.source)
    collection = settings.collection_of(doc.source)
    await qdrant_store.delete_source(sid)          # drop the previous version, if any
    texts = [c["text"] for c in doc.chunks]
    for start in range(0, len(texts), settings.embed_batch):
        batch = doc.chunks[start : start + settings.embed_batch]
        vectors = await ollama_client.embed([c["text"] for c in batch])
        points = []
        for offset, (chunk, vector) in enumerate(zip(batch, vectors, strict=True)):   # one vector per chunk, or fail loudly
            index = start + offset
            points.append({
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{sid}:{index}")),
                "vector": vector,
                "payload": {
                    "source_id": sid, "source": doc.source, "title": doc.title,
                    "kind": doc.kind, "collection": collection, "chunk_index": index, **chunk,
                },
            })
        await qdrant_store.upsert(points)
    cat[sid] = {
        "source": doc.source, "title": doc.title, "kind": doc.kind, "collection": collection, "chunks": len(texts),
        "content_hash": content_hash, "ingested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_catalogue(cat)
    return len(texts)


async def remove_source(sid: str) -> bool:
    cat = load_catalogue()
    if sid not in cat:
        return False
    await qdrant_store.delete_source(sid)
    del cat[sid]
    save_catalogue(cat)
    return True


# ---------------------------------------------------------------- jobs

job: dict = {"running": False}
_task: asyncio.Task | None = None


def _new_job(label: str, total: int) -> None:
    job.clear()
    job.update({
        "running": True, "label": label, "total": total, "done": 0, "current": "",
        "added": 0, "unchanged": 0, "skipped": 0, "chunks": 0, "errors": [],
        "started_at": time.time(), "seconds": 0,
    })


def _finish() -> None:
    job["running"] = False
    job["current"] = ""
    job["seconds"] = round(time.time() - job["started_at"], 1)


async def _run_files(files: list[Path]) -> None:
    try:
        await qdrant_store.ensure_collection()
        cat = load_catalogue()
        for path in files:
            name = source_name(path)
            job["current"] = name
            try:
                content_hash = await asyncio.to_thread(_file_hash, path)
                sid = source_id(name)
                if cat.get(sid, {}).get("content_hash") == content_hash:
                    job["unchanged"] += 1
                    continue
                if kind_of(path) in ("audio", "video"):
                    doc = await load_media(path, name)     # Whisper on the GPU: can take minutes
                else:
                    # PDF parsing is slow, plain CPU work: run it in a thread so the web page stays responsive.
                    doc = await asyncio.to_thread(load_file, path, name)
                if doc is None or not doc.chunks:
                    job["skipped"] += 1
                    continue
                job["chunks"] += await store_document(doc, content_hash, cat)
                job["added"] += 1
            except Exception as exc:          # one bad file must not stop the whole folder
                job["errors"].append(f"{name}: {exc}")
            finally:
                job["done"] += 1
    except Exception as exc:
        job["errors"].append(f"setup: {exc}")
    finally:
        _finish()


async def _run_url(url: str) -> None:
    job["current"] = url
    try:
        await qdrant_store.ensure_collection()
        doc = await load_url(url)
        content_hash = hashlib.sha256("\n".join(c["text"] for c in doc.chunks).encode()).hexdigest()
        job["chunks"] += await store_document(doc, content_hash, load_catalogue())
        job["added"] += 1
    except Exception as exc:
        job["errors"].append(f"{url}: {exc}")
    finally:
        job["done"] = 1
        _finish()


def _start(coro) -> None:
    global _task
    _task = asyncio.create_task(coro)   # keep a reference so the task is not garbage-collected


def start_folder(root: str, rel: str) -> int:
    if job.get("running"):
        raise RuntimeError("Another ingestion is still running")
    folder = resolve(root, rel)
    if not folder.exists():
        raise ValueError(f"Folder not found: {root}/{rel}")
    files = [folder] if folder.is_file() else list_files(folder)
    if len(files) > MAX_FILES_PER_JOB:
        raise ValueError(f"{len(files)} files: pick a smaller folder (limit {MAX_FILES_PER_JOB})")
    _new_job(f"{root}/{rel}".rstrip("/"), len(files))
    _start(_run_files(files))
    return len(files)


def start_files(paths: list[Path], label: str) -> None:
    if job.get("running"):
        raise RuntimeError("Another ingestion is still running")
    _new_job(label, len(paths))
    _start(_run_files(paths))


def start_url(url: str) -> None:
    if job.get("running"):
        raise RuntimeError("Another ingestion is still running")
    _new_job(url, 1)
    _start(_run_url(url))


async def search(query: str, limit: int = 5, collection: str | None = None) -> list[dict]:
    """Embed the question and return the closest chunks, optionally only from one collection."""
    await qdrant_store.ensure_collection()
    vector = (await ollama_client.embed([query]))[0]
    return await qdrant_store.search(vector, limit, collection or None)
