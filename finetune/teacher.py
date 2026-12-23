"""Phase 6, step 2: a big open model (the "teacher") plays our agent; we keep only provably good runs.
Runs on this PC, Python stdlib only.

    python -I finetune/teacher.py --probe                  models on offer + does tool calling work?
    python -I finetune/teacher.py --limit 20               try 20 tasks (needs the agent running)
    python -I finetune/teacher.py                          all tasks; stopping and restarting is safe

The teacher is a model behind AMD Token Lab (OpenAI-compatible API). The key is read from .env
(TOKENLAB_API_KEY) and never printed. For every task from build_data.py:

  1. author   the teacher writes the question (from a library excerpt, a quiz item, a topic...).
              calc / date / sources questions are made by build_data.py and need no author call.
  2. act      the teacher answers it *as our agent*: same system prompt, same rules, same tool
              descriptions. When it calls a tool, this script runs it:
                search_documents  the real search of the running agent (bge-m3 + Qdrant), but only
                                  in the public collections biblioteka + kviz
                calculator        a copy of the agent's safe calculator
                current_datetime  the task's own made-up "now" (so date questions vary)
                list_sources      the public part of the knowledge base
  3. check    right tools? citations only to excerpts that exist? Latin script for Serbian?
              expected number in the answer? Then the teacher grades the answer against the
              reference (the "judge" call). Only runs that pass everything are used for training.

Results: data/finetune/runs.jsonl, one line per task, written at once (a stopped run loses nothing).
"""

import argparse
import ast
import json
import math
import operator
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "finetune"
PUBLIC_COLLECTIONS = ["biblioteka", "kviz"]       # nothing private is ever sent to the cloud
REQUESTS_PER_MINUTE = 28                          # Token Lab allows 30 per key; keep a little margin


def env(name: str, default: str | None = None) -> str | None:
    """Environment variable, else the line NAME=value in .env."""
    if os.environ.get(name):
        return os.environ[name]
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name and value.strip():
                return value.strip()
    return default


# ------------------------------------------------------------------ HTTP

class Api:
    """Token Lab client: rate limit, retries on 429/5xx, token counting."""

    def __init__(self, base: str, key: str):
        self.base, self.key = base.rstrip("/"), key
        self.next_slot = 0.0
        self.lock = threading.Lock()               # several workers share one rate limit and one counter
        self.tokens = {"prompt": 0, "completion": 0, "requests": 0, "cost": 0.0}

    def _wait_turn(self) -> None:
        """Requests start at least 60/REQUESTS_PER_MINUTE seconds apart, whichever worker sends them."""
        with self.lock:
            now = time.time()
            start = max(now, self.next_slot)
            self.next_slot = start + 60 / REQUESTS_PER_MINUTE
        if start > now:
            time.sleep(start - now)

    def call(self, method: str, path: str, body: dict | None = None) -> dict:
        for attempt in range(6):
            self._wait_turn()
            req = urllib.request.Request(
                self.base + path, method=method,
                data=json.dumps(body).encode() if body is not None else None,
                headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                         "User-Agent": "local-ai-agent-teacher"})
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    data = json.loads(resp.read())
            except urllib.error.HTTPError as exc:
                text = exc.read().decode(errors="replace")[:300]
                if exc.code == 403:
                    raise SystemExit(f"403 from Token Lab: the key's 30-day access has ended or is invalid. {text}") from None
                if exc.code == 429 or exc.code >= 500:
                    pause = int(exc.headers.get("Retry-After") or 10 * (attempt + 1))
                    print(f"    {exc.code}, waiting {pause} s ({text[:120]})", flush=True)
                    if exc.code == 429 and "point" in text.lower():
                        raise SystemExit(f"Token Lab points are used up: {text}") from None
                    time.sleep(pause)
                    continue
                raise RuntimeError(f"HTTP {exc.code}: {text}") from None
            except (urllib.error.URLError, TimeoutError) as exc:
                print(f"    network error {exc}, retrying", flush=True)
                time.sleep(10 * (attempt + 1))
                continue
            usage = data.get("usage") or {}
            with self.lock:
                self.tokens["prompt"] += usage.get("prompt_tokens", 0)
                self.tokens["completion"] += usage.get("completion_tokens", 0)
                self.tokens["requests"] += 1
                self.tokens["cost"] += usage.get("cost") or 0.0     # Token Lab reports what each request used
            return data
        raise RuntimeError(f"{path}: gave up after retries")

    def chat(self, model: str, messages: list[dict], tools: list | None = None,
             temperature: float = 0.3, max_tokens: int = 900, think: bool = False) -> dict:
        # No "thinking" before the answer: in the first test the model spent its whole token budget
        # thinking and returned empty answers. The student does not think either.
        # Only the judge thinks: without it, it made careless mistakes (called Latin text "Cyrillic").
        body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": think}}
        if tools:
            body["tools"] = tools
        return self.call("POST", "/chat/completions", body)["choices"][0]["message"]


def clean(text: str | None) -> str:
    """Drop a <think>...</think> block some models put before the answer."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def json_from(text: str) -> dict:
    match = re.search(r"\{.*\}", clean(text), re.DOTALL)
    if not match:
        raise ValueError(f"no JSON in: {text[:200]!r}")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        # Serbian questions often quote titles with "..." inside the JSON string, which breaks it.
        # Fall back to reading each known field up to the next field or the closing brace.
        raw, data = match.group(0), {}
        for key, end in (("question", r'"\s*,\s*"answer"|"\s*\}$'), ("answer", r'"\s*\}$'),
                         ("ok", r"\s*[,}]"), ("reason", r'"\s*\}$')):
            m = re.search(rf'"{key}"\s*:\s*"?(.*?)(?:{end})', raw, re.DOTALL)
            if m:
                data[key] = m.group(1).strip() if key != "ok" else m.group(1).strip().lower() == "true"
        if not data:
            raise
        return data


# ------------------------------------------------------------------ the tools (as in agent/app/tools.py)

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "log": math.log, "log10": math.log10, "sin": math.sin, "cos": math.cos,
          "tan": math.tan, "abs": abs, "round": round}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node: ast.AST) -> float:
    """Copy of the agent's safe calculator: numbers, operators and a few functions, never eval()."""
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
            raise ValueError("number too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"not allowed in a calculation: {ast.dump(node)[:60]}")


def decimal_commas(expr: str) -> str:
    """Copy of tools.decimal_commas: "3,5" is 3.5, but round(pi, 2) keeps its comma."""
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


def location(hit: dict) -> str:
    if hit.get("page"):
        return f"page {hit['page']}"
    if hit.get("start_line"):
        return f"lines {hit['start_line']}-{hit['end_line']}"
    if hit.get("section"):
        return f"section \"{hit['section']}\""
    return ""


class Tools:
    def __init__(self, agent_url: str, prompts: dict, now: str):
        self.agent_url, self.p, self.now = agent_url.rstrip("/"), prompts, now
        self.cfg = prompts["settings"]
        self.next_number = 1                       # [n] numbers continue across searches, as in the agent

    def search_documents(self, query: str) -> str:
        """The agent's real search, over both public collections, merged by score."""
        k = self.cfg["agent_search_k"]
        hits = []
        for collection in PUBLIC_COLLECTIONS:
            url = f"{self.agent_url}/api/search?" + urllib.parse.urlencode({"q": query, "k": k, "collection": collection})
            with urllib.request.urlopen(url, timeout=120) as resp:
                hits += json.loads(resp.read())["hits"]
        hits = sorted(hits, key=lambda h: h["score"], reverse=True)[:k]
        hits = [h for h in hits if h["score"] >= self.cfg["rag_min_score"]]
        if not hits:
            return "No matching excerpts found."
        blocks = []
        for h in hits:
            where = location(h)
            blocks.append(f"[{self.next_number}] {h['source']}{' - ' + where if where else ''}\n"
                          f"{h['text'][: self.cfg['agent_excerpt_chars']]}")
            self.next_number += 1
        return "\n\n".join(blocks)

    def run(self, name: str, args: dict) -> str:
        try:
            if name == "search_documents":
                return self.search_documents(str(args.get("query", "")))
            if name == "calculator":
                return calculator(str(args.get("expression", "")))
            if name == "current_datetime":
                return self.now
            if name == "list_sources":
                return self.p["list_sources"]
            return f"Error: there is no tool called {name}"
        except urllib.error.URLError:
            raise                                  # our agent is down: stop, do not teach "search is broken"
        except Exception as exc:                   # same as the agent: a failing tool is told to the model
            return f"Error while running {name}: {exc}"


# ------------------------------------------------------------------ 1. author

LANG = {"sr": "Serbian (Latin script; use Serbian words, not Croatian ones)", "en": "English"}

_CYR = dict(zip("абвгдђежзијклљмнњопрстћуфхцчџш",
                ["a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "lj", "m", "n", "nj", "o", "p",
                 "r", "s", "t", "ć", "u", "f", "h", "c", "č", "dž", "š"], strict=True))


def latin(text: str) -> str:
    """Serbian Cyrillic -> Latin. The author sometimes translates into Cyrillic although asked not to;
    the mapping is one to one, so fixing it in code is safer than dropping the task."""
    out = []
    for ch in text:
        low = ch.lower()
        if low in _CYR:
            lat = _CYR[low]
            out.append(lat if ch == low else lat[0].upper() + lat[1:])
        else:
            out.append(ch)
    return "".join(out)


def author(api: Api, model: str, task: dict, writers: str) -> tuple[str, str | None]:
    """Returns (question, reference answer or None)."""
    kind, lang = task["kind"], LANG[task["lang"]]
    if "question" in task:                                         # calc, date, sources: made by build_data.py
        return task["question"], None
    if kind == "quiz" and task["lang"] == "en":
        return task["question_en"], task["answer_en"]
    if kind == "kb":
        prompt = (f"Below is an excerpt from a document in a user's knowledge base (file: {task['source']}).\n"
                  f"Write ONE specific factual question that this excerpt answers, with a SHORT exact answer: a name, "
                  f"a number, a year, a place or a title (at most a few words). Not a broad question about themes, "
                  f"influences or opinions. Make it natural and self-contained: name the book or person, and never "
                  f"mention 'the excerpt', 'the text' or 'the document'. Write the question in {lang}. "
                  f"Also give the short correct answer.\n"
                  f'Reply with JSON only: {{"question": "...", "answer": "..."}}\n\nExcerpt:\n{task["excerpt"]}')
    elif kind == "quiz":
        prompt = (f"Translate this quiz question and its answer into {lang}. Keep names, titles and numbers.\n"
                  f"Question: {task['question_en']}\nAnswer: {task['answer_en']}\n"
                  f'Reply with JSON only: {{"question": "...", "answer": "..."}}')
    elif kind == "general":
        prompt = (f"Write ONE message a user could send to a helpful assistant, on the topic: {task['topic']}. "
                  f"It must be answerable from general knowledge (or be small talk), must NOT be about the user's "
                  f"own files, computer or life, and must NOT be about these writers or their books: {writers}. "
                  f"It must NOT be a trivia question with one factual answer (a year, a name, a place): those belong "
                  f"to the quiz in the knowledge base. Make it a request to explain a concept, a how-to, advice, help "
                  f"with code or language, or a short chat line. Write it in {lang}.\n"
                  f'Reply with JSON only: {{"question": "..."}}')
    elif kind == "nokb":
        prompt = (f"Write ONE short question in {lang} in which a user asks their personal assistant about their "
                  f"OWN private information on this topic: {task['topic']} (for example 'Koja je moja lozinka za "
                  f"WiFi?' or 'Kad mi je sledeći ispit?'). Vary the wording.\n"
                  f'Reply with JSON only: {{"question": "..."}}')
    elif kind == "multi":
        prompt = (f"Below is an excerpt from a document in a user's knowledge base (file: {task['source']}).\n"
                  f"Write ONE question in {lang} that needs a year or number from this excerpt AND a calculation: "
                  f"for example how many years passed between two events in it, or how many years ago something "
                  f"happened if today is {task['now']}. Name the person or book so the excerpt can be found by "
                  f"search; never mention 'the excerpt'. Give the correct final number as the answer.\n"
                  f'Reply with JSON only: {{"question": "...", "answer": "<number>"}}\n\nExcerpt:\n{task["excerpt"]}')
    else:
        raise ValueError(f"unknown kind {kind}")
    data = json_from(api.chat(model, [{"role": "user", "content": prompt}], temperature=0.8, max_tokens=400)["content"])
    question, answer = str(data["question"]).strip(), (str(data["answer"]).strip() if data.get("answer") else None)
    if task["lang"] == "sr":
        question, answer = latin(question), (latin(answer) if answer else None)
    return question, answer


# ------------------------------------------------------------------ 2. act (the agent loop)

def system_prompt(p: dict, now: str) -> str:
    """Exactly what agent.run() builds: system prompt + rules + knowledge overview + today's date."""
    overview = p["overview_head"] + p["overview"] + p["now_line"].format(now=now)
    return p["system_prompt"] + "\n\n" + p["agent_rules"] + "\n\n" + overview


# Prompt distillation: only the teacher sees this. The student is trained on the same runs but with
# the app's normal system prompt, so it learns this behaviour without needing the extra words.
# (Without it the teacher wrote long answers padded with facts from its own memory: 60% dropped.)
TEACHER_EXTRA = """

Extra guidance for this run:
- Keep the final answer short: 1-3 sentences, the direct answer first. No headings, no long lists.
- For anything about the knowledge base, use only facts that appear in the tool results. Do not add
  background from your own memory, and never quote text that is not in the tool results.
- For books, writers and any factual trivia question (history, geography, science, art, film, sport,
  "what does X stand for"), ALWAYS call search_documents before answering, even if you know the answer:
  the knowledge base has a quiz collection, and answers must come from it.
- Explanations, how-tos, advice and small talk need no tools: answer them directly.
- For list_sources: give the number of sources and a few example titles, nothing invented.
- Use the calculator for every arithmetic step, even a simple difference of two years.
- Answer in the language of the question: an English question gets an English answer."""


SEARCH_NUDGE = ("(Note for this run: this question must be answered from the knowledge base. "
                "Call search_documents first, then answer from what it returns.)")


def act(api: Api, model: str, p: dict, tools: Tools, question: str, now: str,
        must_search: bool = False) -> tuple[list[dict], list[str], str]:
    """Run the agent loop with the teacher as the brain.
    Returns (trajectory for training, tool names in order, final answer).
    must_search: if the teacher answers from memory, that answer is thrown away and it is reminded
    once (the reminder is only in api_messages, never in the trajectory the student learns from)."""
    system = system_prompt(p, now)
    api_messages = [{"role": "system", "content": system + TEACHER_EXTRA}, {"role": "user", "content": question}]
    trajectory = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    used: list[str] = []
    steps = p["settings"]["agent_max_steps"]
    nudged = False
    for step in range(steps):
        last = step == steps - 1                    # as in the agent: no tools in the last round
        msg = api.chat(model, api_messages, None if last else p["tool_specs"])
        calls = msg.get("tool_calls") or []
        content = clean(msg.get("content"))
        if not calls and must_search and not used and not nudged and not last:
            nudged = True
            api_messages[1] = {"role": "user", "content": question + "\n\n" + SEARCH_NUDGE}
            msg = api.chat(model, api_messages, p["tool_specs"])
            calls = msg.get("tool_calls") or []
            content = clean(msg.get("content"))
        if not calls:
            trajectory.append({"role": "assistant", "content": content})
            return trajectory, used, content
        api_messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        asked = {"role": "assistant", "content": content, "tool_calls": []}
        trajectory.append(asked)
        for call in calls:
            name = call["function"]["name"]
            raw = call["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                args = {}
            result = tools.run(name, args)
            used.append(name)
            asked["tool_calls"].append({"type": "function", "function": {"name": name, "arguments": args}})
            api_messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": result})
            trajectory.append({"role": "tool", "name": name, "content": result})
    return trajectory, used, ""


# ------------------------------------------------------------------ 3. check

def normalize(text: str) -> str:
    """As in eval/run_eval.py: lowercase, '18.993' and '18 993' -> '18993', '−413' -> '-413'."""
    return re.sub(r"(?<=\d)[.,\s ](?=\d{3}(?:\D|$))", "", text.lower().replace("−", "-"))


def checks(task: dict, used: list[str], answer: str, trajectory: list[dict], reference: str | None) -> dict:
    expected = task.get("expected_tools")
    excerpts = sum(len(re.findall(r"^\[\d+\] ", m["content"], re.M)) for m in trajectory if m.get("name") == "search_documents")
    prose = re.sub(r"```.*?```|`[^`\n]*`", "", answer, flags=re.DOTALL)   # code like lista[n] is not a citation
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", prose)]
    result = {
        "answered": bool(answer.strip()) and "<tool_call>" not in answer,
        "tools": (expected is None or (not used if expected == [] else all(t in used for t in expected))),
        "citations": "[n]" not in prose.lower() and all(1 <= n <= excerpts for n in cited),
        "script": task["lang"] != "sr" or not re.search(r"[\u0400-\u04FF]", answer + trajectory[1]["content"]),
        "text_tool_call": not re.search(r"\b(calculator|search_documents|current_datetime|list_sources)\s*\(", answer),
    }
    groups = task.get("must_include")
    if task["kind"] == "multi" and reference and re.fullmatch(r"-?\d+", reference.replace(" ", "")):
        groups = [[reference.replace(" ", "")]]
    if groups:
        text = normalize(answer)
        result["expected_value"] = all(any(normalize(o) in text for o in g) for g in groups)
    return result


def judge(api: Api, model: str, task: dict, question: str, reference: str | None, trajectory: list[dict], answer: str) -> tuple[bool, str]:
    seen = "\n\n".join(f"[{m['name']}] {m['content'][:1500]}" for m in trajectory if m["role"] == "tool") or "(no tools used)"
    expectation = {
        "nokb": "The user's documents do not contain this private information. A good answer says clearly that it "
                "was not found in the user's documents and does not invent it.",
        "sources": "A good answer summarizes or lists what is in the knowledge base, based on the list_sources result.",
        "general": "Judge the answer by your own knowledge: it must be correct and helpful.",
    }.get(task["kind"], f"Reference answer: {reference}" if reference else "Judge correctness from the tool results.")
    prompt = (f"You are grading an assistant's answer. In this conversation today is {task['now']}. The assistant's "
              f"system prompt states this date and time, so a date answer given without any tool is grounded, "
              f"not invented: judge it against this date.\n"
              f"Question: {question}\n{expectation}\n\n"
              f"Tool results the assistant saw:\n{seen}\n\nAssistant's answer:\n{answer}\n\n"
              f"The answer passes only if ALL hold: (1) it is factually correct (consistent with the reference / tool "
              f"results, nothing invented); (2) it is written in {task['lang'] == 'sr' and 'Serbian' or 'English'} "
              f"(the script was already checked by code: do not judge Latin vs. Cyrillic); (3) it is concise and "
              f"directly answers the question; (4) the Serbian, if any, is grammatical and natural.\n"
              f'Reply with JSON only: {{"ok": true or false, "reason": "<short>"}}')
    data = json_from(api.chat(model, [{"role": "user", "content": prompt}], temperature=0.0,
                              max_tokens=3000, think=True)["content"])
    return bool(data.get("ok")), str(data.get("reason", ""))[:200]


# ------------------------------------------------------------------ main

def probe(api: Api, model: str | None) -> None:
    models = [m["id"] for m in api.call("GET", "/models").get("data", [])]
    print("models on offer:")
    for m in models:
        print(f"  {m}")
    model = model or next((m for m in models if "qwen" in m.lower()), models[0] if models else None)
    if not model:
        raise SystemExit("no models listed")
    print(f"\ntool-calling test with {model}:")
    calc_spec = [{"type": "function", "function": {
        "name": "calculator", "description": "Evaluate an arithmetic expression exactly.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}]
    t0 = time.time()
    msg = api.chat(model, [{"role": "system", "content": "Use the calculator tool for any arithmetic."},
                           {"role": "user", "content": "Koliko je 487 * 39?"}], calc_spec)
    print(f"  {time.time() - t0:.1f} s, tool_calls: {json.dumps(msg.get('tool_calls'), ensure_ascii=False)[:300]}")
    print(f"  content: {clean(msg.get('content'))[:200]!r}")
    print(f"  tokens so far: {api.tokens}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="list models and test tool calling, nothing else")
    ap.add_argument("--model", default=env("TOKENLAB_MODEL"), help="teacher model id (see --probe)")
    ap.add_argument("--limit", type=int, default=0, help="at most this many new tasks")
    ap.add_argument("--kinds", default="", help="comma-separated kinds, e.g. calc,kb")
    ap.add_argument("--agent", default=env("AGENT_URL", "http://localhost:8000"))
    ap.add_argument("--workers", type=int, default=4, help="tasks worked on at the same time")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows console: č, ć, đ, ž, š

    key = env("TOKENLAB_API_KEY")
    if not key:
        raise SystemExit("TOKENLAB_API_KEY is not set (.env)")
    api = Api(env("TOKENLAB_BASE_URL", "https://api.tokenlab.amd.com/v1"), key)
    if args.probe:
        probe(api, args.model)
        return
    if not args.model:
        raise SystemExit("choose a teacher: --model <id> or TOKENLAB_MODEL in .env (list them with --probe)")

    prompts = json.loads((DATA / "prompts.json").read_text(encoding="utf-8"))
    tasks = [json.loads(line) for line in (DATA / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.kinds:
        tasks = [t for t in tasks if t["kind"] in args.kinds.split(",")]
    runs_path = DATA / "runs.jsonl"
    done = set()
    if runs_path.exists():
        done = {json.loads(line)["id"] for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [t for t in tasks if t["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    # Library folders are named after the writers: general questions must stay away from them.
    with (DATA / "corpus.jsonl").open(encoding="utf-8") as f:
        writers = "; ".join(sorted({json.loads(line)["source"].split("/")[3] for line in f
                                    if json.loads(line)["source"].count("/") >= 4}))
    print(f"{len(done)} tasks already done, {len(todo)} to go, teacher {args.model}, "
          f"{args.workers} at a time", flush=True)

    def run_task(task: dict) -> dict:
        t0 = time.time()
        record = {"id": task["id"], "kind": task["kind"], "lang": task["lang"], "model": args.model}
        try:
            question, reference = author(api, args.model, task, writers)
            tools = Tools(args.agent, prompts, task["now"])
            trajectory, used, answer = act(api, args.model, prompts, tools, question, task["now"],
                                           must_search="search_documents" in (task.get("expected_tools") or []))
            result = checks(task, used, answer, trajectory, reference)
            ok = all(result.values())
            if ok:                                  # the judge is asked only when everything else passed
                ok, reason = judge(api, args.model, task, question, reference, trajectory, answer)
                result["judge"], record["judge_reason"] = ok, reason
            record.update({"question": question, "reference": reference, "tools_used": used,
                           "answer": answer, "checks": result, "kept": ok, "trajectory": trajectory})
        except urllib.error.URLError as exc:        # only our agent's search raises this (see Tools.run)
            record["fatal"] = f"cannot reach the agent at {args.agent} (is Docker running?): {exc}"
        except (RuntimeError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            record.update({"kept": False, "error": str(exc)[:300]})
        record["seconds"] = round(time.time() - t0, 1)
        return record

    # Several tasks at once: one task waits for its answers most of the time, so with one worker
    # the 30-requests-per-minute limit was never reached. Api._wait_turn keeps us under it.
    kept = finished = 0
    with runs_path.open("a", encoding="utf-8", newline="\n") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_task, t) for t in todo]
        for future in as_completed(futures):
            record = future.result()
            if "fatal" in record:                   # not written: the task is tried again next time
                for f in futures:
                    f.cancel()
                raise SystemExit(record["fatal"])
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            finished += 1
            kept += record["kept"]
            failed = [k for k, v in record.get("checks", {}).items() if not v] or ([record["error"][:60]] if "error" in record else [])
            print(f"[{finished}/{len(todo)}] {'KEEP' if record['kept'] else 'drop'} {record['id']:10} "
                  f"{record['seconds']:5.1f}s tools={record.get('tools_used', [])} {failed or ''} "
                  f"{record.get('question', '')[:60]!r}", flush=True)
            if finished % 50 == 0:
                print(f"--- kept {kept}/{finished} · requests {api.tokens['requests']} · cost {api.tokens['cost']:.4f}", flush=True)

    print(f"\nkept {kept}/{len(todo)} · requests {api.tokens['requests']} · "
          f"tokens in {api.tokens['prompt']}, out {api.tokens['completion']} · cost {api.tokens['cost']:.4f}")


if __name__ == "__main__":
    main()
