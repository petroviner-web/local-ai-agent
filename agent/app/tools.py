"""Tools the agent can decide to use (phase 4).

A tool = a normal Python function + a description in JSON Schema. The descriptions are
sent to the model with every request; the model does not run anything itself. It only
answers "please call calculator with expression='17*23'", our code runs the function,
and the result goes back to the model as a new message.

Each tool here covers a known weakness of a small language model:
  search_documents   it does not know your documents          -> look them up
  calculator         it guesses arithmetic (17*23 = 401!)     -> compute exactly
  current_datetime   it does not know today's date            -> ask the clock
  list_sources       it does not know what is in the knowledge base
"""

import ast
import math
import operator
import re
from datetime import datetime
from zoneinfo import ZoneInfo

from . import ingest
from .config import settings
from .rag import location  # same "page 3 / lines 10-20 / section" labels as in RAG

# ------------------------------------------------------------------ descriptions (sent to the model)

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Search the user's own indexed documents, notes, code projects and saved web pages. "
                "Use it for any question about the user's files, projects, computer, GPU, models, settings, "
                "measurements or decisions. "
                "Returns numbered excerpts; cite them as [n]."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look for, in any language"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate an arithmetic expression exactly. Always use it instead of calculating yourself. "
                "Supports + - * / // % ** ( ), sqrt, log, log10, sin, cos, tan, pi, e, abs, round."
            ),
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "For example: 17*23 or sqrt(2)*100"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "current_datetime",
            "description": "The current date, time and weekday in the user's time zone.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_sources",
            "description": "List what is in the user's knowledge base: indexed files and web pages.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

# ------------------------------------------------------------------ calculator (safe)

_BIN = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "abs": abs, "round": round,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node: ast.AST) -> float:
    """Walk the parsed expression and allow only numbers, operators and a few functions.
    Never use eval(): with eval the model (or a document it read) could run any Python code."""
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1e100):
            raise ValueError("number too large")           # 9**9**9 would freeze the server
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"not allowed in a calculation: {ast.dump(node)[:60]}")


def decimal_commas(expr: str) -> str:
    """Serbian "3,5" means 3.5, but in round(pi, 2) or log(8, 2) the comma separates arguments.
    (Found by the unit tests: replacing every comma broke both functions.)
    So a comma between digits is a decimal comma only when the expression calls no function."""
    if re.search(r"[a-z]\s*\(", expr):
        return expr
    return re.sub(r"(?<=\d),(?=\d)", ".", expr)


def calculator(expression: str) -> str:
    expr = decimal_commas(expression.replace("×", "*").replace("÷", "/").replace("^", "**"))
    try:
        value = _eval(ast.parse(expr, mode="eval"))
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        return f"Error: {exc}"
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return f"{expression} = {value}"


# ------------------------------------------------------------------ other tools

def current_datetime() -> str:
    now = datetime.now(ZoneInfo(settings.timezone))
    return now.strftime(f"%A, %d %B %Y, %H:%M ({settings.timezone})")


def list_sources() -> str:
    cat = ingest.load_catalogue()
    if not cat:
        return "The knowledge base is empty."
    lines = [f"- {s['title']} ({s['kind']}, {s['source']}, {s['chunks']} chunks)" for s in cat.values()]
    return f"{len(lines)} sources:\n" + "\n".join(lines[:60])


def knowledge_overview(max_titles: int = 30) -> str:
    """A short summary of what the knowledge base covers, for the agent's system prompt.
    Without it a small model cannot know that "warp size" or "my GPU" is something to search for."""
    cat = ingest.load_catalogue()
    if not cat:
        return "The knowledge base is empty."
    groups: dict[str, int] = {}
    titles: list[str] = []
    for s in cat.values():
        parts = s["source"].split("/")
        group = "/".join(parts[:2]) if parts[0] in ("projects", "inbox") else "web pages"
        groups[group] = groups.get(group, 0) + 1
        if s["kind"] in ("markdown", "pdf", "docx", "web", "audio", "video") and len(titles) < max_titles:
            # File names say more than first headings ("05-hip-gpu-pretraga.md" vs "Šta smo uradili").
            titles.append(s["title"] if s["kind"] == "web" else parts[-1])
    lines = [f"- {g}: {n} files" for g, n in sorted(groups.items())]
    return "Collections:\n" + "\n".join(lines) + "\nDocument titles: " + "; ".join(titles)


async def search_documents(query: str, first_number: int, collection: str | None = None) -> tuple[str, list[dict]]:
    """Returns (text for the model, hits for the page). Numbers continue across several searches.
    `collection` is the one picked on the page; the model itself does not choose it."""
    hits = await ingest.search(query, settings.agent_search_k, collection)
    hits = [h for h in hits if h["score"] >= settings.rag_min_score]
    if not hits:
        return "No matching excerpts found.", []
    blocks = []
    for n, h in enumerate(hits, start=first_number):
        where = location(h)
        text = h["text"][: settings.agent_excerpt_chars]     # keep the 4096-token context from overflowing
        blocks.append(f"[{n}] {h['source']}{' - ' + where if where else ''}\n{text}")
    return "\n\n".join(blocks), hits
