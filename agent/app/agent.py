"""The agent loop (phase 4): the model decides which tools to use, we run them.

    question
       │
       ▼
  ┌─► model (with the tool descriptions) ──── answer text? ──► done, stream it to the page
  │        │
  │        └── tool calls? e.g. search_documents("ports 127.0.0.1"), calculator("17*23")
  │                │
  │                ▼
  │           our code runs each tool  (the model never runs anything itself)
  │                │
  └──── results go back as "tool" messages, and the model is asked again

The difference to phase 3 (RAG): there we *always* searched once, before the model saw
the question. Here the model chooses: search, search again with other words, calculate,
look at the clock, or answer directly. At most agent_max_steps rounds, so it cannot loop forever.
"""

import json
import re
from collections.abc import AsyncIterator

from . import ingest, ollama_client, rag, tools
from .config import settings

AGENT_RULES = """You are an assistant with tools. Decide yourself which tools you need.

When to use which tool:
- Anything about the user ("my", "moj", "naš"), their files, projects, computer, GPU, models, settings,
  measurements or decisions: call search_documents BEFORE answering. Never say "no information"
  without searching first. If the excerpts do not answer it, search once more with other words.
- Any arithmetic, even simple: call calculator. Never calculate in your head.
- Today's date, time or weekday: call current_datetime.
- "What is in the knowledge base / what do you know about my files": call list_sources.
- Books, writers and quiz topics that are in the knowledge base (see the overview below): call
  search_documents first, even if you think you know the answer.
- General world knowledge that is not about the user: answer directly without tools.
- A question can need several tools: first find the facts, then calculate with them.

Examples:
- "Koliko je 12 * 37?" -> calculator("12*37")
- "Which port does my Qdrant use?" -> search_documents("Qdrant port")
- "How fast is my model, and how many tokens is that per hour?" -> search_documents("model speed tokens per second"),
  then calculator with the number you found, e.g. calculator("14*3600")
- "Who wrote Hamlet?" -> answer directly

Citations: write [n] only for excerpts that search_documents actually returned, never otherwise.
Copy dates, numbers and names exactly as written in the excerpts; when answering in another
language, translate the words around them, never the numbers (e.g. "Wednesday, December 16th" ->
"sreda, 16. decembar").
If the tools do not give the answer, say so. Be concise."""


async def run(model: str, history: list[dict], question: str, think: bool | None,
              collection: str | None = None) -> AsyncIterator[dict]:
    """`collection` limits every document search to one knowledge collection (picked on the page)."""
    # The agent also gets a short overview of the knowledge base, so it can tell which questions
    # are worth a search_documents call (e.g. "warp size" -> the GPU docs are in there).
    overview = "The user's knowledge base (search it with search_documents):\n" + tools.knowledge_overview()
    # Today's date goes straight into the prompt (as big chat assistants do): in tests the small model
    # assumed it was 2025 instead of calling current_datetime for "how many days until New Year".
    overview += f"\n\nNow: {tools.current_datetime()}. Use this date for any question about today, days or weeks."
    messages = [{"role": "system", "content": settings.system_prompt + "\n\n" + AGENT_RULES + "\n\n" + overview}]
    messages += history[-settings.rag_history_messages :]
    messages.append({"role": "user", "content": question})

    next_source_number = 1

    # Forced first step: a small (4B) model is unreliable at *deciding* to search; in tests it
    # answered "no information" without looking. So the first search_documents call is made
    # automatically, written into the conversation exactly as if the model had asked for it.
    # From there on the model decides: search again, calculate, check the clock, or answer.
    # But only when the documents really match: injected search results made the model stop using
    # its other tools (no clock for "days until New Year", mental arithmetic instead of calculator).
    # Questions about the user's material scored 0.57-0.75 in tests, arithmetic/date ones ~0.45.
    if settings.agent_auto_search and ingest.load_catalogue():
        query = rag.search_query(question, history)
        yield {"type": "tool_call", "name": "search_documents", "arguments": {"query": query}, "auto": True}
        result, hits = await _run_tool("search_documents", {"query": query}, next_source_number, collection)
        best = max((h["score"] for h in hits), default=0.0)
        if best >= settings.agent_auto_search_min_score:
            call = {"function": {"name": "search_documents", "arguments": {"query": query}}}
            messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            messages.append({"role": "tool", "tool_name": "search_documents", "content": result})
            yield _sources_event(hits, next_source_number)
            next_source_number += len(hits)
            yield {"type": "tool_result", "name": "search_documents", "summary": _summary("search_documents", result, hits)}
        else:
            yield {"type": "tool_result", "name": "search_documents",
                   "summary": f"best match {best:.2f} < {settings.agent_auto_search_min_score}: not relevant, left out"}
    for step in range(settings.agent_max_steps):
        content, calls = "", []
        last_round = step == settings.agent_max_steps - 1
        # In the last round no tools are offered, so the model has to answer with what it has.
        done_event = None
        async for event in ollama_client.chat_stream(model, messages, think, None if last_round else tools.TOOL_SPECS):
            if event["type"] == "tool_calls":
                calls += event["calls"]
            elif event["type"] == "content":
                content += event["text"]
                yield event
            elif event["type"] == "done":
                done_event = event               # held back: only the final answer gets stats
            else:
                yield event                      # thinking, error

        if not calls and not last_round:
            # Found by the phase-5 eval: the model sometimes *writes* calculator("487*39") as its
            # answer instead of making a real tool call. Treat such text as the call it meant.
            calls = _text_tool_call(content)
            if calls:
                yield {"type": "content_reset"}  # the page clears the half-shown text
                content = ""
        if not calls:
            if done_event:
                yield done_event
            return                               # the model answered: finished

        # Remember what the model asked for, then add one "tool" message per call with the result.
        messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        for call in calls:
            name = call["function"]["name"]
            args = call["function"].get("arguments") or {}
            if isinstance(args, str):            # some models send arguments as a JSON string
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            yield {"type": "tool_call", "name": name, "arguments": args}

            result, hits = await _run_tool(name, args, next_source_number, collection)
            if hits:
                yield _sources_event(hits, next_source_number)
                next_source_number += len(hits)
            yield {"type": "tool_result", "name": name, "summary": _summary(name, result, hits)}
            messages.append({"role": "tool", "tool_name": name, "content": result})


async def _run_tool(name: str, args: dict, first_number: int, collection: str | None = None) -> tuple[str, list[dict]]:
    try:
        if name == "search_documents":
            return await tools.search_documents(str(args.get("query", "")), first_number, collection)
        if name == "calculator":
            return tools.calculator(str(args.get("expression", ""))), []
        if name == "current_datetime":
            return tools.current_datetime(), []
        if name == "list_sources":
            return tools.list_sources(), []
        return f"Error: there is no tool called {name}", []
    except Exception as exc:                     # a failing tool is reported to the model, not a crash
        return f"Error while running {name}: {exc}", []


_ARG_NAME = {"calculator": "expression", "search_documents": "query"}
_TEXT_CALL = re.compile(
    r"^\W*(calculator|search_documents|current_datetime|list_sources)\s*\(\s*(?:\w+\s*=\s*)?[\"']?(.*?)[\"']?\s*\)\W*$",
    re.DOTALL,
)


def _text_tool_call(content: str) -> list[dict]:
    """If the whole answer is just a tool call written as text, turn it into a real call."""
    match = _TEXT_CALL.match(content.strip())
    if not match:
        return []
    name, arg = match.group(1), match.group(2).strip()
    args = {_ARG_NAME[name]: arg} if name in _ARG_NAME else {}
    return [{"function": {"name": name, "arguments": args}}]


def _sources_event(hits: list[dict], first_number: int) -> dict:
    return {"type": "sources", "append": True, "sources": [
        {"n": first_number + i, "title": h["title"], "source": h["source"], "kind": h["kind"],
         "location": tools.location(h), "score": round(h["score"], 3), "text": h["text"]}
        for i, h in enumerate(hits)
    ]}


def _summary(name: str, result: str, hits: list[dict]) -> str:
    if name == "search_documents":
        return f"{len(hits)} excerpts" if hits else "nothing found"
    first_line = result.splitlines()[0] if result else ""
    return first_line[:120]
