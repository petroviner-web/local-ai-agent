"""OpenAI-compatible API: /v1/models and /v1/chat/completions.

Many tools (Open WebUI, Continue in VS Code, LangChain, n8n, the `openai` Python package)
already speak this format. Point them at http://localhost:8000/v1 with API_KEY as the key,
and they use our agent - with its RAG and tools - without a line of code of their own.

The model name picks the mode, because an OpenAI client sends only a model and messages:
  local-agent             agent with tools, default CHAT_MODEL
  local-rag               always search the documents first, then answer with sources
  local-chat              the plain model, no documents
  local-rag/qwen3:4b      any mode with any downloaded chat model
Two optional extra fields (the openai package sends them with extra_body={...}):
  "collection": "moje" | "biblioteka" | "kviz"     "think": true | false

Sources are added to the end of the answer as text, because OpenAI's format has no place for
them; non-streamed responses also carry them in an extra "sources" field.
"""

import json
import re
import time
import uuid
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict

from . import answer, ollama_client
from .config import settings

router = APIRouter(prefix="/v1")

MODES = ("agent", "rag", "chat")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: str | list[dict[str, Any]] | None = None


class CompletionRequest(BaseModel):
    # extra="allow": clients also send temperature, top_p, user... which we accept and ignore
    model_config = ConfigDict(extra="allow")
    model: str
    messages: list[ChatMessage]
    stream: bool = False
    collection: str | None = None
    think: bool | None = None


def _error(status: int, message: str, code: str = "invalid_request") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error", "code": code}}, status)


def parse_model(name: str) -> tuple[str, str]:
    """'local-rag/qwen3:4b' -> ('rag', 'qwen3:4b'); 'local-agent' -> ('agent', CHAT_MODEL);
    a plain Ollama name -> ('chat', name), so the API also works as a plain model proxy."""
    prefix, _, model = name.partition("/")
    if prefix.startswith("local-") and prefix[6:] in MODES:
        return prefix[6:], model or settings.chat_model
    return "chat", name


def _text(content: str | list[dict[str, Any]] | None) -> str:
    """OpenAI content is a string or a list of parts ([{"type": "text", "text": ...}, ...])."""
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
    return content or ""


def _sources_footer(sources: list[dict]) -> str:
    if not sources:
        return ""
    lines = [f"[{s['n']}] {s['title']}{' - ' + s['location'] if s.get('location') else ''}" for s in sources]
    return "\n\nSources:\n" + "\n".join(lines)


# The agent sometimes writes a tool call as plain text and the agent loop then runs it
# ("content_reset"). Text already streamed to an OpenAI client cannot be taken back, so text
# that could still turn out to be such a call is held back until it clearly is not.
_TOOL_NAMES = ("calculator", "search_documents", "current_datetime", "list_sources")


def _could_be_tool_call(text: str) -> bool:
    start = re.sub(r"^\W+", "", text)
    return not start or any(n.startswith(start[: len(n)]) for n in _TOOL_NAMES)


@router.get("/models")
async def list_models() -> dict:
    try:
        names = [m["name"] for m in await ollama_client.list_chat_models()]
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Cannot reach Ollama: {exc}") from exc
    ids = [f"local-{mode}" for mode in MODES] + [f"local-{mode}/{n}" for mode in MODES for n in names]
    now = int(time.time())
    return {"object": "list", "data": [{"id": i, "object": "model", "created": now, "owned_by": "local"} for i in ids]}


@router.post("/chat/completions")
async def chat_completions(req: CompletionRequest):
    mode, model = parse_model(req.model)
    # System messages from the client are left out: each mode has its own system prompt with
    # the RAG and tool rules, and a second one confuses the small model. Tool messages too.
    turns = [{"role": m.role, "content": _text(m.content)} for m in req.messages if m.role in ("user", "assistant")]
    if not turns or turns[-1]["role"] != "user":
        return _error(400, "The last message must be the user's question")
    history, question = turns[:-1], turns[-1]["content"]
    stream = answer.events(mode, model, history, question, req.think, req.collection)
    cid, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())

    if not req.stream:
        content, sources, tokens = "", [], 0
        async for ev in stream:
            kind = ev["type"]
            if kind == "content":
                content += ev["text"]
            elif kind == "content_reset":
                content = ""
            elif kind == "sources":
                sources = sources + ev["sources"] if ev.get("append") else ev["sources"]
            elif kind == "done":
                tokens = ev.get("tokens", 0)
            elif kind == "error":
                return _error(502, ev["text"], "upstream_error")
        return {
            "id": cid, "object": "chat.completion", "created": created, "model": req.model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content.strip() + _sources_footer(sources)}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": tokens, "total_tokens": tokens},
            "sources": sources,
        }

    def chunk(delta: dict, finish: str | None = None) -> str:
        body = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": req.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"

    async def sse():
        # Server-sent events: "data: {...}" lines, the last one "data: [DONE]".
        yield chunk({"role": "assistant", "content": ""})
        held, flowing, sources = "", False, []
        async for ev in stream:
            kind = ev["type"]
            if kind == "content":
                if flowing:
                    yield chunk({"content": ev["text"]})
                    continue
                held += ev["text"]
                if mode != "agent" or not _could_be_tool_call(held):
                    yield chunk({"content": held})
                    held, flowing = "", True
            elif kind == "content_reset":
                held = ""
            elif kind == "tool_call":
                flowing = False          # the next round of the agent starts with a fresh check
            elif kind == "sources":
                sources = sources + ev["sources"] if ev.get("append") else ev["sources"]
            elif kind == "error":
                err = {"error": {"message": ev["text"], "type": "upstream_error"}}
                yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"
                break
        tail = held + _sources_footer(sources)
        if tail:
            yield chunk({"content": tail})
        yield chunk({}, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")
