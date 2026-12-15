"""Retrieval-augmented generation: answer from your own documents.

For every question:
  1. RETRIEVE  embed the question and fetch the closest chunks from Qdrant (ingest.search)
  2. FILTER    drop weak matches (below rag_min_score)
  3. AUGMENT   put the chunks, numbered [1], [2]..., into the prompt next to the question
  4. GENERATE  the model answers and cites the numbers; the page shows which chunk each number is

The model itself never "learns" the documents: it reads them fresh for every question,
like an open-book exam.
"""

from . import ingest
from .config import settings

RAG_RULES = """You answer using excerpts from the user's own documents, shown before the question.
Rules:
1. For facts about the user's documents, projects or setup, rely only on the excerpts.
2. Cite every excerpt you use with its number in square brackets, for example [1] or [2][3].
3. If the excerpts do not contain the answer, say clearly that you did not find it in the documents.
   Only then may you add general knowledge, and say that it is general knowledge.
4. Be concise and do not invent file names, numbers or settings.
5. Copy dates, numbers and names exactly as they are written in the excerpts. When you answer in
   another language, translate the words around them, never the numbers themselves."""


def location(hit: dict) -> str:
    if hit.get("start_sec") is not None:              # audio / video: time range
        from .loaders import clock
        return f"@ {clock(hit['start_sec'])}-{clock(hit['end_sec'])}"
    if hit.get("page"):
        return f"page {hit['page']}"
    if hit.get("start_line"):
        return f"lines {hit['start_line']}-{hit['end_line']}"
    if hit.get("section"):
        return f"section \"{hit['section']}\""
    return ""


def search_query(question: str, history: list[dict]) -> str:
    """What we search with. A short follow-up ("and on Linux?") means little on its own,
    so the previous question is added to give the search some context."""
    previous = [m["content"] for m in history if m["role"] == "user"]
    if len(question.split()) < 6 and previous:
        return f"{previous[-1]}\n{question}"
    return question


async def retrieve(question: str, history: list[dict], collection: str | None = None) -> list[dict]:
    hits = await ingest.search(search_query(question, history), settings.rag_top_k, collection)
    hits = [h for h in hits if h["score"] >= settings.rag_min_score]
    return fit_budget(hits)


def fit_budget(hits: list[dict]) -> list[dict]:
    """Keep the excerpts inside the model's context window (4096 tokens).

    Found by the phase-5 eval: code chunks are split by lines, not characters, so five of them
    once added up to 5019 tokens and Ollama refused the request. Now every excerpt is cut to
    rag_excerpt_chars and the best-ranked ones are kept until rag_context_chars is used up."""
    kept, used = [], 0
    for h in hits:
        text = h["text"][: settings.rag_excerpt_chars]
        if kept and used + len(text) > settings.rag_context_chars:
            break
        kept.append({**h, "text": text})
        used += len(text)
    return kept


def build_messages(history: list[dict], question: str, hits: list[dict] | None) -> list[dict]:
    """System rules + recent conversation + (excerpts + question)."""
    system = settings.system_prompt
    if hits is not None:
        system += "\n\n" + RAG_RULES
    messages = [{"role": "system", "content": system}]
    messages += history[-settings.rag_history_messages :]

    if hits is None:                          # documents switched off: plain chat
        messages.append({"role": "user", "content": question})
        return messages

    if hits:
        blocks = []
        for n, h in enumerate(hits, start=1):
            where = location(h)
            blocks.append(f"[{n}] {h['source']}{' - ' + where if where else ''}\n{h['text']}")
        excerpts = "\n\n".join(blocks)
    else:
        excerpts = "(no matching excerpts were found in the documents)"
    messages.append({"role": "user", "content": f"Excerpts from my documents:\n\n{excerpts}\n\nQuestion: {question}"})
    return messages


def sources_event(hits: list[dict]) -> dict:
    """What the page needs to show the sources under the answer."""
    return {
        "type": "sources",
        "sources": [
            {
                "n": n, "title": h["title"], "source": h["source"], "kind": h["kind"],
                "location": location(h), "score": round(h["score"], 3), "text": h["text"],
            }
            for n, h in enumerate(hits, start=1)
        ],
    }
