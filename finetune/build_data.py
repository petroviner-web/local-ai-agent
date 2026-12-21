"""Phase 6, step 1: build the raw material for LoRA fine-tuning. Runs on this PC, Python stdlib only.

    python -I finetune/build_data.py            (from the repo folder)

Nothing here needs a GPU, Docker or a download. It writes three files to data/finetune/:

  corpus.jsonl   every public chunk (inbox/library + inbox/quiz), cut exactly as the agent cuts
                 them (same chunking.py, same Markdown sections). On the AMD cloud the teacher
                 searches these with the same bge-m3 model, so its tool results look like ours.
  prompts.json   the agent's own system prompt, rules and tool descriptions, read straight from
                 agent/app/*.py, so the student learns exactly the prompt it will see in the app.
  tasks.jsonl    what the teacher is asked to do, one task per line (see KINDS below).

The idea of the whole phase (distillation with rejection sampling):
  1. a big open model (the "teacher") plays our agent on the cloud, with the same tools,
  2. we keep only the runs that are provably right (right tool, right answer, real citations),
  3. the small model (the "student", Qwen3 1.7B) is trained with LoRA to repeat those runs.

Privacy: only inbox/library (Wikipedia) and inbox/quiz (Open Trivia DB) are read. Your projects,
notes and recordings never leave this computer.

Fairness: the eval questions (eval/questions.json) must not leak into training. Library documents
that eval questions point to are never used to *write* training questions (they stay searchable,
because the real knowledge base has them too), and quiz items an eval question asks about are left out.
"""

import argparse
import ast
import importlib.util
import json
import random
import re
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "agent" / "app"
DATA = ROOT / "data"
OUT = DATA / "finetune"
PUBLIC = ["inbox/library", "inbox/quiz"]        # the only folders that may go to the cloud

# How many tasks of each kind. Some are thrown away later (wrong teacher runs), that is expected.
KINDS = {
    "kb": 900,        # a library excerpt -> the teacher writes a question about it -> search_documents
    "quiz": 400,      # an Open Trivia question with a known answer -> search_documents
    "calc": 250,      # arithmetic and word problems, answer computed here -> calculator
    "date": 150,      # today / weekday / days until ..., answer computed here -> date in the prompt or tools
    "sources": 60,    # "what is in my knowledge base?" -> list_sources
    "general": 250,   # world knowledge, small talk -> answer directly, no tools
    "nokb": 120,      # about the user's private things that are not in the base -> search, then "not found"
    "multi": 120,     # a year from an excerpt + a calculation -> search_documents, then calculator
}
SERBIAN_SHARE = 0.7   # most questions in Serbian (Latin script), the rest in English

WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEKDAYS_SR = ["ponedeljak", "utorak", "sreda", "četvrtak", "petak", "subota", "nedelja"]
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August",
             "September", "October", "November", "December"]
MONTHS_SR = ["januar", "februar", "mart", "april", "maj", "jun", "jul", "avgust",
             "septembar", "oktobar", "novembar", "decembar"]


# ------------------------------------------------------------------ reading the agent's own code

def load_module(path: Path):
    """chunking.py uses only the standard library, so it can be loaded without the rest of the app."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def constants(path: Path, names: set[str], cls: str | None = None) -> dict:
    """Read literal values (strings, numbers, lists, dicts) from a .py file without importing it.
    Importing agent/app would need FastAPI, httpx, pydantic...; reading the source needs nothing."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = tree.body
    if cls:
        body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body
    found = {}
    for node in body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            name, value = node.target.id, node.value
        else:
            continue
        if name in names:
            found[name] = ast.literal_eval(value)
    if missing := names - set(found):
        raise SystemExit(f"{path.name}: {missing} not found - did the agent code change?")
    return found


def agent_prompt_parts() -> dict:
    """The two pieces of agent.run() that are built at run time, as templates."""
    source = (APP / "agent.py").read_text(encoding="utf-8")
    head = re.search(r'overview = "(.*?)" \+ tools\.knowledge_overview\(\)', source)
    now = re.search(r'overview \+= f"(.*?)\{tools\.current_datetime\(\)\}(.*?)"', source)
    if not head or not now:
        raise SystemExit("agent.py: overview / Now: lines not found - did the agent code change?")
    def unescape(s: str) -> str:              # "\\n" in the source -> a real line break
        return ast.literal_eval(f'"{s}"')

    return {"overview_head": unescape(head.group(1)),
            "now_line": unescape(now.group(1)) + "{now}" + unescape(now.group(2))}


# ------------------------------------------------------------------ corpus (same cutting as loaders.py)

def markdown_blocks(text: str) -> list[tuple[str | None, str]]:
    """Copy of loaders._markdown_blocks (loaders.py imports httpx and settings, so it is not loaded)."""
    blocks, heading, body, in_code = [], None, [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else re.match(r"^(#{1,6})\s+(.*)", line)
        if match:
            if any(b.strip() for b in body):
                blocks.append((heading, "\n".join(body)))
            heading, body = match.group(2).strip(), []
        else:
            body.append(line)
    if any(b.strip() for b in body):
        blocks.append((heading, "\n".join(body)))
    return blocks


def collection_of(source: str, cfg: dict) -> str:
    for prefix, name in cfg["collection_rules"].items():
        if source.startswith(prefix):
            return name
    return cfg["default_collection"]


def build_corpus(cfg: dict, chunking) -> tuple[list[dict], list[dict]]:
    chunks, catalogue = [], []
    for base in PUBLIC:
        for path in sorted((DATA / base).rglob("*")):
            rel = path.relative_to(DATA)
            if not path.is_file() or any(p.startswith(".") for p in rel.parts):
                continue
            kind = {".md": "markdown", ".markdown": "markdown", ".txt": "text"}.get(path.suffix.lower())
            if not kind:
                continue                                  # quiz.json etc. are not indexed by the agent either
            source, text = rel.as_posix(), path.read_text(encoding="utf-8", errors="replace")
            if kind == "markdown":
                blocks = markdown_blocks(text)
                title = next((h for h, _ in blocks if h), path.stem)
            else:
                blocks, title = [(None, text)], path.stem
            doc = []
            for heading, body in blocks:
                for piece in chunking.split_text(body, cfg["chunk_size"], cfg["chunk_overlap"]):
                    doc.append({"text": f"{heading}\n\n{piece}" if heading else piece, "section": heading})
            collection = collection_of(source, cfg)
            for i, c in enumerate(doc):
                chunks.append({"id": f"{source}#{i}", "source": source, "title": title, "kind": kind,
                               "collection": collection, "chunk_index": i, **c})
            catalogue.append({"source": source, "title": title, "kind": kind,
                              "collection": collection, "chunks": len(doc)})
    return chunks, catalogue


def compare_with_index(catalogue: list[dict]) -> None:
    """Check: do we cut the files like the running agent did? (data/state/sources.json)"""
    state = DATA / "state" / "sources.json"
    if not state.exists():
        print("  (no data/state/sources.json, chunk check skipped)")
        return
    indexed = {s["source"]: s["chunks"] for s in json.loads(state.read_text(encoding="utf-8")).values()}
    same = sum(indexed.get(c["source"]) == c["chunks"] for c in catalogue)
    differ = [c["source"] for c in catalogue if c["source"] in indexed and indexed[c["source"]] != c["chunks"]]
    missing = [c["source"] for c in catalogue if c["source"] not in indexed]
    print(f"  chunk check vs. the agent's index: {same}/{len(catalogue)} files cut identically", end="")
    print(f", {len(differ)} differ, {len(missing)} not indexed" if differ or missing else "")
    for s in (differ + missing)[:5]:
        print(f"    {s}")


def overview(catalogue: list[dict], max_titles: int = 30) -> str:
    """Same text as tools.knowledge_overview(), but from the public catalogue only."""
    groups: dict[str, int] = {}
    titles: list[str] = []
    for s in catalogue:
        parts = s["source"].split("/")
        group = "/".join(parts[:2]) if parts[0] in ("projects", "inbox") else "web pages"
        groups[group] = groups.get(group, 0) + 1
        if len(titles) < max_titles:
            titles.append(parts[-1])
    lines = [f"- {g}: {n} files" for g, n in sorted(groups.items())]
    return "Collections:\n" + "\n".join(lines) + "\nDocument titles: " + "; ".join(titles)


def list_sources_text(catalogue: list[dict]) -> str:
    """Same text as tools.list_sources()."""
    lines = [f"- {s['title']} ({s['kind']}, {s['source']}, {s['chunks']} chunks)" for s in catalogue]
    return f"{len(lines)} sources:\n" + "\n".join(lines[:60])


# ------------------------------------------------------------------ held-out eval material

def held_out() -> tuple[list[str], list[str]]:
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
    sources = [s.lower() for q in questions if q["category"] == "library" for s in q.get("expected_source", [])]
    answers = [o.lower() for q in questions if q["category"] == "quiz" for g in q["must_include"] for o in g]
    return sources, answers


# ------------------------------------------------------------------ task makers

def fmt_number(value: float) -> list[str]:
    """Accepted spellings of a result: 12.5 -> ["12.5", "12,5"]; 18993 -> ["18993"]."""
    if abs(value - round(value)) < 1e-9:
        return [str(int(round(value)))]
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return [text, text.replace(".", ",")]


def calc_task(rng: random.Random, lang: str) -> dict:
    a, b, c = rng.randint(12, 999), rng.randint(3, 99), rng.randint(2, 500)
    p = rng.choice([5, 10, 15, 18, 20, 25, 30, 40])
    root = rng.randint(4, 99)
    sq = root ** 2
    fuel, h = rng.randint(5, 9), c % 12 + 1
    # (question, the expression a good answer would calculate, its value computed here in Python)
    templates = {
        "sr": [
            (f"Koliko je {a} * {b}?", f"{a}*{b}", a * b),
            (f"Izračunaj {a} + {b} - {c}.", f"{a}+{b}-{c}", a + b - c),
            (f"Koliko je {p}% od {a * 10}?", f"{a * 10}*{p}/100", a * 10 * p / 100),
            (f"Koliki je kvadratni koren iz {sq}?", f"sqrt({sq})", root),
            (f"Podeli {a * b} sa {b}.", f"{a * b}/{b}", a),
            (f"Koliko je {b} na kvadrat?", f"{b}**2", b * b),
            (f"Imam {b} kutija sa po {c} jabuka. Koliko je to ukupno jabuka?", f"{b}*{c}", b * c),
            (f"Auto troši {fuel} litara na 100 km. Koliko litara potroši na {a} km?", f"{fuel}*{a}/100", fuel * a / 100),
            (f"Plata je {a * 100} dinara, a porez je {p}%. Koliko dinara je porez?", f"{a * 100}*{p}/100", a * p),
            (f"Ako jedna knjiga košta {c} dinara, koliko koštaju {b} knjige?", f"{c}*{b}", c * b),
        ],
        "en": [
            (f"What is {a} times {b}?", f"{a}*{b}", a * b),
            (f"Calculate {a} + {b} - {c}.", f"{a}+{b}-{c}", a + b - c),
            (f"What is {p}% of {a * 10}?", f"{a * 10}*{p}/100", a * 10 * p / 100),
            (f"What is the square root of {sq}?", f"sqrt({sq})", root),
            (f"A train goes {b} km/h for {h} hours. How far does it travel?", f"{b}*{h}", b * h),
            (f"I have {a} euros and spend {c % a}. How much is left?", f"{a}-{c % a}", a - c % a),
        ],
    }
    question, expr, value = rng.choice(templates[lang])
    return {"question": question, "expression": expr, "must_include": [fmt_number(value)],
            "expected_tools": ["calculator"]}


def date_task(rng: random.Random, lang: str, now: datetime) -> dict:
    sr = lang == "sr"
    pick = rng.randrange(5)
    if pick == 0:
        q = "Koji je danas dan u nedelji?" if sr else "What day of the week is it today?"
        groups = [[WEEKDAYS_SR[now.weekday()], WEEKDAYS_EN[now.weekday()]]]
    elif pick == 1:
        q = "Koliko dana je ostalo do Nove godine?" if sr else "How many days are left until New Year?"
        groups = [[str((datetime(now.year + 1, 1, 1) - now.replace(hour=0, minute=0)).days)]]
    elif pick == 2:
        n = rng.choice([3, 7, 10, 14, 30, 45, 100])
        t = now + timedelta(days=n)
        q = f"Koji će datum biti za {n} dana?" if sr else f"What will the date be in {n} days?"
        groups = [[str(t.day)], [MONTHS_SR[t.month - 1][:3], MONTHS_EN[t.month - 1][:3].lower(), f"{t.month}."]]
    elif pick == 3:
        year = rng.randint(1800, now.year - 1)
        q = f"Koliko je godina prošlo od {year}. godine do danas?" if sr else f"How many years have passed since {year}?"
        groups = [[str(now.year - year)]]
    else:
        q = "Koja je danas godina i mesec?" if sr else "Which year and month is it now?"
        groups = [[str(now.year)], [MONTHS_SR[now.month - 1][:3], MONTHS_EN[now.month - 1][:3].lower()]]
    # No fixed tool: the date is in the system prompt, so answering directly is fine; a calculator
    # call for a subtraction is fine too. Only the answer is checked.
    return {"question": q, "must_include": groups, "expected_tools": None}


SOURCES_QUESTIONS = {
    "sr": ["Šta sve ima u mojoj bazi znanja?", "Koje dokumente si indeksirao?", "Koje izvore imaš?",
           "Pokaži mi spisak fajlova u bazi.", "Šta znaš o mojim fajlovima, šta je ubačeno?",
           "Koliko izvora ima u bazi znanja?", "Nabroj dokumente iz moje baze."],
    "en": ["What is in my knowledge base?", "Which documents have you indexed?", "List my sources.",
           "What files do you know about?"],
}
GENERAL_TOPICS = [
    "astronomija", "hemija", "fizika", "biologija", "geografija Evrope", "geografija sveta", "programiranje u Pythonu",
    "Git i GitHub", "Linux komande", "kuvanje i recepti", "sport", "zdravlje i san", "istorija nauke", "muzika",
    "srpska gramatika i pravopis", "saveti za učenje", "putovanja", "životinje", "računarske mreže", "matematički pojmovi",
    "ekonomija i novac", "filmovi", "pozdrav i kratko ćaskanje", "zahvaljivanje i rastanak", "objašnjenje pojma iz IT-a",
    "elektronika i struja", "vreme i klima", "jezici sveta",
]
PRIVATE_TOPICS = [
    "lozinka za WiFi", "broj telefona prijatelja", "raspored ispita", "račun za struju", "ocene na fakultetu",
    "beleške sa sastanka", "adresa stana", "lekarski nalaz", "plan treninga", "lista za kupovinu",
    "rođendan člana porodice", "PIN kartice", "dugovanja prijateljima", "šifra od laptopa", "ugovor o zakupu",
]


def build_tasks(chunks: list[dict], rng: random.Random, timezone: str) -> list[dict]:
    held_sources, held_answers = held_out()

    def is_held(src: str) -> bool:
        return any(h in src.lower() for h in held_sources)

    library = [c for c in chunks if c["collection"] == "biblioteka" and not c["source"].endswith("SOURCES.md")
               and len(c["text"]) >= 400 and not is_held(c["source"])]
    quiz = json.loads((DATA / "inbox" / "quiz" / "quiz.json").read_text(encoding="utf-8"))
    quiz = [q for q in quiz if not any(a in q["answer"].lower() for a in held_answers)
            and q["answer"] not in ("True", "False")]    # true/false items are statements, not questions
    with_year = [c for c in library if re.search(r"\b1[5-9]\d\d\b", c["text"])]
    print(f"  held out: {len(held_sources)} eval document names, "
          f"{len(json.loads((DATA / 'inbox' / 'quiz' / 'quiz.json').read_text(encoding='utf-8'))) - len(quiz)} quiz items")

    def spread(pool: list[dict], n: int) -> list[dict]:
        """n chunks, spread over as many different documents as possible."""
        by_doc: dict[str, list[dict]] = {}
        for c in pool:
            by_doc.setdefault(c["source"], []).append(c)
        for lst in by_doc.values():
            rng.shuffle(lst)
        picked, docs = [], list(by_doc)
        while len(picked) < n and any(by_doc.values()):
            rng.shuffle(docs)
            for d in docs:
                if by_doc[d] and len(picked) < n:
                    picked.append(by_doc[d].pop())
        return picked

    def random_now() -> datetime:
        start = datetime(2025, 1, 1, 7)
        return start + timedelta(days=rng.randrange(3 * 365), hours=rng.randrange(16), minutes=rng.randrange(60))

    tasks = []

    def add(kind: str, fields) -> None:
        """fields(task, now) -> the kind-specific part of the task."""
        now = random_now()
        lang = "sr" if rng.random() < SERBIAN_SHARE else "en"
        task = {"id": f"{kind}-{sum(t['kind'] == kind for t in tasks):04d}", "kind": kind, "lang": lang,
                "now": f"{WEEKDAYS_EN[now.weekday()]}, {now:%d} {MONTHS_EN[now.month - 1]} {now:%Y, %H:%M} ({timezone})",
                "now_iso": now.isoformat(timespec="minutes")}
        task.update(fields(task, now))
        tasks.append(task)

    for c in spread(library, KINDS["kb"]):
        add("kb", fields=lambda t, now, c=c: {"chunk_id": c["id"], "source": c["source"], "excerpt": c["text"],
                                               "expected_tools": ["search_documents"]})
    for q in rng.sample(quiz, min(KINDS["quiz"], len(quiz))):
        add("quiz", fields=lambda t, now, q=q: {"question_en": q["question"], "answer_en": q["answer"],
                                                 "expected_tools": ["search_documents"]})
    for _ in range(KINDS["calc"]):
        add("calc", fields=lambda t, now: calc_task(rng, t["lang"]))
    for _ in range(KINDS["date"]):
        add("date", fields=lambda t, now: date_task(rng, t["lang"], now))
    for _ in range(KINDS["sources"]):
        add("sources", fields=lambda t, now: {"question": rng.choice(SOURCES_QUESTIONS[t["lang"]]),
                                               "expected_tools": ["list_sources"]})
    for _ in range(KINDS["general"]):
        add("general", fields=lambda t, now: {"topic": rng.choice(GENERAL_TOPICS), "expected_tools": []})
    for _ in range(KINDS["nokb"]):
        add("nokb", fields=lambda t, now: {"topic": rng.choice(PRIVATE_TOPICS), "expected_tools": ["search_documents"]})
    for c in spread(with_year, KINDS["multi"]):
        add("multi", fields=lambda t, now, c=c: {"chunk_id": c["id"], "source": c["source"], "excerpt": c["text"],
                                                  "expected_tools": ["search_documents", "calculator"]})
    rng.shuffle(tasks)
    return tasks


# ------------------------------------------------------------------ main

def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)     # same seed = same tasks, so a run can be repeated
    args = ap.parse_args()
    rng = random.Random(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    cfg = constants(APP / "config.py", {
        "chunk_size", "chunk_overlap", "system_prompt", "collection_rules", "default_collection",
        "agent_search_k", "agent_excerpt_chars", "rag_min_score", "agent_max_steps", "timezone"}, cls="Settings")
    rules = constants(APP / "agent.py", {"AGENT_RULES"})["AGENT_RULES"]
    specs = constants(APP / "tools.py", {"TOOL_SPECS"})["TOOL_SPECS"]
    chunking = load_module(APP / "chunking.py")

    print("corpus")
    chunks, catalogue = build_corpus(cfg, chunking)
    print(f"  {len(catalogue)} public files, {len(chunks)} chunks")
    compare_with_index(catalogue)
    write_jsonl(OUT / "corpus.jsonl", chunks)

    prompts = {
        "system_prompt": cfg["system_prompt"], "agent_rules": rules, "tool_specs": specs,
        **agent_prompt_parts(), "overview": overview(catalogue), "list_sources": list_sources_text(catalogue),
        "settings": {k: cfg[k] for k in ("agent_search_k", "agent_excerpt_chars", "rag_min_score",
                                          "agent_max_steps", "timezone")},
        "built_at": datetime.now().isoformat(timespec="seconds"), "seed": args.seed,
    }
    (OUT / "prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1), encoding="utf-8")

    print("tasks")
    tasks = build_tasks(chunks, rng, cfg["timezone"])
    write_jsonl(OUT / "tasks.jsonl", tasks)
    counts = {k: sum(t["kind"] == k for t in tasks) for k in KINDS}
    sr = sum(t["lang"] == "sr" for t in tasks)
    print(f"  {len(tasks)} tasks: " + ", ".join(f"{k} {n}" for k, n in counts.items()))
    print(f"  languages: sr {sr}, en {len(tasks) - sr}")
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
