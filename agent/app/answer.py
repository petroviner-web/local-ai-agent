"""One answer, as a stream of small events, for any of the three modes.

Shared by our own API (/api/chat, NDJSON for the web page) and the OpenAI-compatible API
(/v1/chat/completions, see openai_api.py): both only change how the events are sent out.

Events: {"type": "content"|"thinking"|"sources"|"content_reset"|"tool_call"|"tool_result"|"done"|"error", ...}
"""

from collections.abc import AsyncIterator
from typing import Literal

import httpx

from . import agent, ollama_client, rag

Mode = Literal["chat", "rag", "agent"]


async def events(mode: Mode, model: str, history: list[dict], question: str,
                 think: bool | None = None, collection: str | None = None) -> AsyncIterator[dict]:
    # chat  = plain model (phase 1)
    # rag   = always search the documents first, then answer with sources (phase 3)
    # agent = the model decides which tools to use: search, calculator, clock... (phase 4)
    if mode == "agent":
        async for event in agent.run(model, history, question, think, collection):
            yield event
        return
    hits = None
    if mode == "rag":
        try:
            hits = await rag.retrieve(question, history, collection)
        except httpx.HTTPError as exc:
            yield {"type": "error", "text": f"Search failed: {exc}"}
            return
        yield rag.sources_event(hits)
    messages = rag.build_messages(history, question, hits)
    async for event in ollama_client.chat_stream(model, messages, think):
        yield event
