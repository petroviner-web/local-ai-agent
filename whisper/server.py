"""Speech-to-text service: audio/video in, text with timestamps out.

  GET  /health                 is a GPU visible, which models are loaded
  POST /transcribe/path        {"path": "/data/inbox/meeting.mp4", "device": "cuda"}   (files the agent can see)
  POST /transcribe/file        multipart upload (a short microphone recording)
  POST /unload                 free the models (GPU memory goes back to Ollama)

Whisper listens to 30-second windows and writes what it hears; faster-whisper runs it on
CTranslate2 with int8 weights. Measured on the GTX 1650:
  - large-v3-turbo int8 needs ~1.1 GB of GPU memory and just fits next to Ollama's models (~2.9 GB);
  - loading it takes 30-60 s, a 4 s question then takes ~5 s, a 56 s recording ~8 s;
  - on the CPU one 30 s window costs ~60 s, too slow for the microphone.
So everything runs on the GPU and the model stays loaded for KEEP_ALIVE seconds after use.
"""

import asyncio
import gc
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import ctranslate2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from faster_whisper import WhisperModel
from pydantic import BaseModel

MODELS_DIR = os.environ.get("WHISPER_MODELS_DIR", "/models")
GPU_MODEL = os.environ.get("WHISPER_GPU_MODEL", "large-v3-turbo")
CPU_MODEL = os.environ.get("WHISPER_CPU_MODEL", "large-v3-turbo")
CPU_THREADS = int(os.environ.get("WHISPER_CPU_THREADS", "4"))
ALLOWED_ROOTS = ("/data/", "/projects/")

# A short, well punctuated example in the right language nudges Whisper to write punctuation,
# capitals and, for Serbian, the Latin script (same trick as in StefClip).
PROMPTS = {
    "sr": "Zdravo i dobro došli. Danas pričamo o nekoliko stvari. Spremni? Hajde da počnemo!",
    "hr": "Bok i dobro došli. Danas pričamo o nekoliko stvari. Spremni? Krenimo!",
    "bs": "Zdravo i dobro došli. Danas pričamo o nekoliko stvari. Spremni? Hajmo početi!",
    "en": "Hello, and welcome. Today we'll talk about a few things. Ready? Let's begin!",
}
SERBO_CROATIAN = {"sr", "hr", "bs"}
CYR = dict(zip(
    "АБВГДЂЕЖЗИЈКЛЉМНЊОПРСТЋУФХЦЧЏШабвгдђежзијклљмнњопрстћуфхцчџш",
    ["A", "B", "V", "G", "D", "Đ", "E", "Ž", "Z", "I", "J", "K", "L", "Lj", "M", "N", "Nj", "O", "P", "R", "S",
     "T", "Ć", "U", "F", "H", "C", "Č", "Dž", "Š",
     "a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "lj", "m", "n", "nj", "o", "p", "r", "s",
     "t", "ć", "u", "f", "h", "c", "č", "dž", "š"],
    strict=True,                                  # 60 letters each: a missing one would shift all others
))


def to_latin(text: str) -> str:
    """Whisper often writes Serbian in Cyrillic; the knowledge base and the user use Latin."""
    return "".join(CYR.get(ch, ch) for ch in text)


KEEP_ALIVE = int(os.environ.get("WHISPER_KEEP_ALIVE", "600"))   # seconds a model stays loaded after use

_models: dict[str, WhisperModel] = {}
_last_used: dict[str, float] = {}
_lock = asyncio.Lock()      # one transcription at a time: two at once would not fit in memory


async def _expire_idle_models() -> None:
    """Like Ollama's keep_alive: loading turbo takes 30-60 s, using it ~5 s, so keep it a while,
    but give the memory back when nobody has spoken for KEEP_ALIVE seconds."""
    while True:
        await asyncio.sleep(30)
        async with _lock:
            for device in [d for d, t in _last_used.items() if time.time() - t > KEEP_ALIVE]:
                _free(device)
                _last_used.pop(device, None)


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(_expire_idle_models())
    yield
    task.cancel()


app = FastAPI(title="whisper", version="0.2.0", lifespan=lifespan)


def _model(device: str) -> WhisperModel:
    if device not in _models:
        name = GPU_MODEL if device == "cuda" else CPU_MODEL
        # int8: smallest memory footprint, and safe on GTX 16xx cards where float16 can misbehave.
        _models[device] = WhisperModel(name, device=device, compute_type="int8",
                                       download_root=MODELS_DIR, cpu_threads=CPU_THREADS)
    return _models[device]


def _free(device: str | None = None) -> None:
    for d in [device] if device else list(_models):
        _models.pop(d, None)
    gc.collect()            # CTranslate2 releases GPU memory when the model object is destroyed


def _transcribe(source: str, device: str, language: str | None) -> dict:
    t0 = time.time()
    model = _model(device)
    load_seconds = time.time() - t0
    segments, info = model.transcribe(
        source,
        language=language,
        initial_prompt=PROMPTS.get(language or ""),
        vad_filter=True,                     # skip silence: faster, fewer invented words in pauses
        beam_size=5,
        condition_on_previous_text=False,    # stops a mistake from repeating in every later window
    )
    fix = to_latin if info.language in SERBO_CROATIAN else (lambda t: t)
    out = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": fix(s.text).strip()} for s in segments]
    return {
        "language": info.language,
        "language_probability": round(info.language_probability, 3),
        "duration": round(info.duration, 2),
        "device": device,
        "model": GPU_MODEL if device == "cuda" else CPU_MODEL,
        "load_seconds": round(load_seconds, 1),
        "seconds": round(time.time() - t0, 1),
        "text": " ".join(s["text"] for s in out),
        "segments": out,
    }


async def _run(source: str, device: str, language: str | None, keep_loaded: bool) -> dict:
    if device == "cuda" and ctranslate2.get_cuda_device_count() == 0:
        device = "cpu"
    async with _lock:
        try:
            return await asyncio.to_thread(_transcribe, source, device, language)
        except Exception as exc:
            _free(device)
            raise HTTPException(500, f"transcription failed: {exc}") from exc
        finally:
            _last_used[device] = time.time()
            if not keep_loaded:
                _free(device)
                _last_used.pop(device, None)


@app.get("/health")
async def health() -> dict:
    return {"cuda_devices": ctranslate2.get_cuda_device_count(), "loaded": list(_models),
            "gpu_model": GPU_MODEL, "cpu_model": CPU_MODEL}


class PathRequest(BaseModel):
    path: str
    device: str = "cuda"
    language: str | None = None
    keep_loaded: bool = True


@app.post("/transcribe/path")
async def transcribe_path(req: PathRequest) -> dict:
    path = str(Path(req.path).resolve())
    if not path.startswith(ALLOWED_ROOTS) or not Path(path).is_file():
        raise HTTPException(400, "file not found under /data or /projects")
    return await _run(path, req.device, req.language, req.keep_loaded)


@app.post("/transcribe/file")
async def transcribe_file(file: UploadFile = File(...), device: str = Form("cuda"),
                          language: str | None = Form(None)) -> dict:
    suffix = Path(file.filename or "audio.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        return await _run(tmp.name, device, language or None, keep_loaded=True)


@app.post("/unload")
async def unload() -> dict:
    async with _lock:
        _free()
    return {"loaded": list(_models)}
