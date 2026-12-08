"""Talking to the whisper service (speech-to-text).

Whisper large-v3-turbo (~1.1 GB on the GPU) just fits next to Ollama's two models, so normally
nothing has to give way. If the GPU is full anyway (e.g. a bigger chat model was picked), the
transcription fails with an out-of-memory error; then Ollama is asked to free its models and
the transcription is tried once more. Ollama reloads its models by itself on the next question.
"""

import httpx

from . import ollama_client
from .config import settings

# Transcribing an hour of audio can take minutes, so no read timeout.
_TIMEOUT = httpx.Timeout(10.0, read=None)


def _out_of_memory(text: str) -> bool:
    text = text.lower()
    return "out of memory" in text or "cuda failed" in text or "cublas" in text


async def _post(path: str, **kwargs) -> dict:
    async with httpx.AsyncClient(base_url=settings.whisper_url, timeout=_TIMEOUT) as client:
        resp = await client.post(path, **kwargs)
        if resp.status_code != 200:
            raise RuntimeError(f"whisper {resp.status_code}: {resp.text[:300]}")
        return resp.json()


async def transcribe_path(path: str, device: str = "cuda") -> dict:
    """A file the agent can see (/data or /projects): used when indexing audio and video."""
    body = {"path": path, "device": device}
    try:
        return await _post("/transcribe/path", json=body)
    except RuntimeError as exc:
        if device != "cuda" or not _out_of_memory(str(exc)):
            raise
        await ollama_client.unload_all()        # make room, then try once more
        return await _post("/transcribe/path", json=body)


async def transcribe_upload(data: bytes, filename: str, language: str | None = None) -> dict:
    """A short microphone recording from the browser."""
    form = {"device": "cuda"}
    if language:
        form["language"] = language
    try:
        return await _post("/transcribe/file", files={"file": (filename, data)}, data=form)
    except RuntimeError as exc:
        if not _out_of_memory(str(exc)):
            raise
        await ollama_client.unload_all()
        return await _post("/transcribe/file", files={"file": (filename, data)}, data=form)


async def health() -> dict:
    async with httpx.AsyncClient(base_url=settings.whisper_url, timeout=3.0) as client:
        resp = await client.get("/health")
        resp.raise_for_status()
        return resp.json()
