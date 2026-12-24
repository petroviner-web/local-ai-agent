"""Phase 5: measure answer quality on a fixed test set (eval/questions.json).

Two kinds of measurement:
  retrieval   only the search: is the right document among the top results?  (fast, no LLM)
  answers     the whole pipeline per mode (chat / rag / agent): is the answer right, are the
              citations real, did the agent pick the right tool, how long did it take?

Checks are simple and transparent: an answer is "correct" if it contains the expected facts
(e.g. "18993", "bge-m3"). That misses well-phrased answers with other wording, but it never
"believes" a confident wrong answer, and the same test gives the same score every time.

Run inside the agent container (the app listens on localhost:8000 there):
  docker compose exec agent python /eval/run_eval.py --modes chat,rag,agent
  docker compose exec agent python /eval/run_eval.py --retrieval-only
  docker compose exec agent python /eval/run_eval.py --modes rag,agent --resume /data/eval/<time>.json
Results: /data/eval/<time>.json (every answer, written after each one) and <time>.md (summary tables).
A stopped run is continued with --resume: answers already in the .json are not asked again.
"""

import argparse
import json
import re
import statistics
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

API = "http://localhost:8000"
TZ = ZoneInfo("Europe/Belgrade")
WEEKDAYS = {
    0: ["ponedeljak", "ponedjeljak", "monday"], 1: ["utorak", "tuesday"], 2: ["sreda", "srijeda", "wednesday"],
    3: ["četvrtak", "cetvrtak", "thursday"], 4: ["petak", "friday"], 5: ["subota", "saturday"], 6: ["nedelja", "nedjelja", "sunday"],
}


# ------------------------------------------------------------------ checking an answer

def normalize(text: str) -> str:
    """Lowercase and drop thousands separators, so '18.993' and '18 993' both match '18993'.
    The typographic minus '−' counts as '-' (found while building fine-tuning data)."""
    text = text.lower().replace("−", "-")
    return re.sub(r"(?<=\d)[.,\s ](?=\d{3}(?:\D|$))", "", text)


def expected_groups(q: dict) -> list[list[str]]:
    if q.get("dynamic") == "weekday":
        return [WEEKDAYS[datetime.now(TZ).weekday()]]
    if q.get("dynamic") == "days_to_new_year":
        today = datetime.now(TZ).date()
        return [[str((date(today.year + 1, 1, 1) - today).days)]]
    return q["must_include"]


def is_correct(answer: str, groups: list[list[str]]) -> bool:
    text = normalize(answer)
    return all(any(normalize(option) in text for option in group) for group in groups)


def citation_problems(answer: str, source_count: int) -> int:
    """Citations that point at nothing: '[n]' placeholders, or [5] when only 3 sources exist."""
    bad = len(re.findall(r"\[n\]", answer, re.IGNORECASE))
    for number in re.findall(r"\[(\d+)\]", answer):
        if int(number) < 1 or int(number) > source_count:
            bad += 1
    return bad


# ------------------------------------------------------------------ calling the app

def ask(client: httpx.Client, model: str, mode: str, question: str, think: bool | None = None) -> dict:
    t0 = time.time()
    body = {"model": model, "mode": mode, "messages": [{"role": "user", "content": question}]}
    if think is not None:                 # only for thinking models (qwen3:1.7b, qwen3:4b); others reject it
        body["think"] = think
    resp = client.post(f"{API}/api/chat", json=body)
    seconds = time.time() - t0
    answer, sources, tools_called, errors, auto_search_used = "", [], [], [], False
    for line in resp.text.splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if ev["type"] == "content":
            answer += ev["text"]
        elif ev["type"] == "content_reset":
            answer = ""
            tools_called.append("(text call)")       # marks that a written-out tool call was executed
        elif ev["type"] == "sources":
            sources += ev["sources"]
            auto_search_used = auto_search_used or mode == "agent"
        elif ev["type"] == "tool_call" and not ev.get("auto"):
            tools_called.append(ev["name"])
        elif ev["type"] == "error":
            errors.append(ev["text"])
    return {"answer": answer, "sources": [s["source"] for s in sources], "tools": tools_called,
            "auto_search_used": auto_search_used, "errors": errors, "seconds": round(seconds, 1)}


def tool_ok(q: dict, r: dict) -> bool:
    want = q.get("expected_tool")
    if want == "none":
        return not r["tools"]
    if want == "search_documents":
        return "search_documents" in r["tools"] or r["auto_search_used"]
    return want in r["tools"]


def source_ok(q: dict, sources: list[str]) -> bool | None:
    want = q.get("expected_source")
    if not want:
        return None
    return any(w.lower() in s.lower() for s in sources for w in want)


# ------------------------------------------------------------------ runs

def run_retrieval(client: httpx.Client, questions: list[dict], k: int = 5) -> dict:
    rows, hit1, hitk, rr = [], 0, 0, []
    docs = [q for q in questions if q.get("expected_source")]
    for q in docs:
        hits = client.get(f"{API}/api/search", params={"q": q["question"], "k": k}).json()["hits"]
        rank = next((i + 1 for i, h in enumerate(hits) if source_ok(q, [h["source"]])), None)
        hit1 += rank == 1
        hitk += rank is not None
        rr.append(1 / rank if rank else 0)
        rows.append({"id": q["id"], "rank": rank, "top": hits[0]["source"] if hits else None,
                     "top_score": round(hits[0]["score"], 3) if hits else None})
    n = len(docs)
    if n == 0:
        return None                              # e.g. --only with calculation questions only
    return {"questions": n, "hit@1": hit1 / n, f"hit@{k}": hitk / n, "mrr": statistics.mean(rr), "rows": rows}


def run_answers(client: httpx.Client, questions: list[dict], modes: list[str], model: str,
                results: list[dict], save, think: bool | None = None) -> list[dict]:
    """Ask every question in every mode. `results` may already hold answers from an interrupted
    run (--resume): those are skipped. After every answer `save` writes the file, so stopping a
    long run never loses the answers that are already done."""
    done = {(r["mode"], r["id"]) for r in results}
    for mode in modes:
        for q in questions:
            if (mode, q["id"]) in done:
                continue
            r = ask(client, model, mode, q["question"], think)
            r.update({
                "id": q["id"], "category": q["category"], "mode": mode,
                "correct": is_correct(r["answer"], expected_groups(q)),
                "bad_citations": citation_problems(r["answer"], len(r["sources"])),
                "source_ok": source_ok(q, r["sources"]) if mode != "chat" else None,
                "tool_ok": tool_ok(q, r) if mode == "agent" else None,
            })
            mark = "OK " if r["correct"] else "BAD"
            print(f"[{mode:5}] {mark} {q['id']:18} {r['seconds']:6.1f}s  tools={r['tools']}  {r['answer'][:70]!r}", flush=True)
            for err in r["errors"]:                  # printed at once: a stopped run must not lose them
                print(f"        ERROR: {err[:300]}", flush=True)
            results.append(r)
            save(results)
    return results


# ------------------------------------------------------------------ report

def pct(values: list[bool]) -> str:
    values = [v for v in values if v is not None]
    return f"{100 * sum(values) / len(values):.0f}% ({sum(values)}/{len(values)})" if values else "-"


def report(retrieval: dict | None, results: list[dict], model: str) -> str:
    out = [f"# Eval {datetime.now(TZ):%Y-%m-%d %H:%M}  (model: {model})", ""]
    if retrieval:
        out += ["## Retrieval (search only)", "",
                f"questions: {retrieval['questions']} · hit@1: {retrieval['hit@1']:.0%} · "
                f"hit@5: {retrieval['hit@5']:.0%} · MRR: {retrieval['mrr']:.2f}", "",
                "| id | rank of right doc | top result | score |", "|---|---|---|---|"]
        out += [f"| {r['id']} | {r['rank'] or 'miss'} | {r['top']} | {r['top_score']} |" for r in retrieval["rows"]]
        out.append("")
    if results:
        modes = list(dict.fromkeys(r["mode"] for r in results))
        cats = list(dict.fromkeys(r["category"] for r in results))
        out += ["## Answers by mode", "", "| metric | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
        by = {m: [r for r in results if r["mode"] == m] for m in modes}
        out.append("| correct | " + " | ".join(pct([r["correct"] for r in by[m]]) for m in modes) + " |")
        out.append("| right source found | " + " | ".join(pct([r["source_ok"] for r in by[m]]) for m in modes) + " |")
        out.append("| right tool (agent) | " + " | ".join(pct([r["tool_ok"] for r in by[m]]) for m in modes) + " |")
        out.append("| answers with fake citations | " + " | ".join(pct([r["bad_citations"] > 0 for r in by[m]]) for m in modes) + " |")
        out.append("| median seconds | " + " | ".join(f"{statistics.median([r['seconds'] for r in by[m]]):.1f}" for m in modes) + " |")
        out += ["", "## Correct answers by category", "", "| category | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
        for c in cats:
            out.append(f"| {c} | " + " | ".join(pct([r["correct"] for r in by[m] if r["category"] == c]) for m in modes) + " |")
        out += ["", "## Every answer", "", "| mode | id | ok | tools | sec | answer |", "|---|---|---|---|---|---|"]
        for r in results:
            ans = r["answer"].replace("\n", " ").replace("|", "/")[:110]
            out.append(f"| {r['mode']} | {r['id']} | {'✅' if r['correct'] else '❌'} | {','.join(r['tools']) or '-'} | {r['seconds']} | {ans} |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="chat,rag,agent")
    ap.add_argument("--model", default="qwen3:4b-instruct")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated question ids")
    ap.add_argument("--out", default="/data/eval")
    ap.add_argument("--resume", default="", help="a .json of an interrupted run: skip answers it already has")
    ap.add_argument("--think", choices=["default", "on", "off"], default="default",
                    help="thinking models only: 'off' compares them fairly with the fine-tuned student, "
                         "which was trained without thinking")
    args = ap.parse_args()
    think = {"default": None, "on": True, "off": False}[args.think]

    questions = json.loads(Path(__file__).with_name("questions.json").read_text(encoding="utf-8"))["questions"]
    if args.only:
        wanted = set(args.only.split(","))
        questions = [q for q in questions if q["id"] in wanted]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        json_path = Path(args.resume)
        previous = json.loads(json_path.read_text(encoding="utf-8"))
        results = previous.get("results", [])
        print(f"resuming {json_path.name}: {len(results)} answers already done", flush=True)
    else:
        tag = re.sub(r"[^A-Za-z0-9.]+", "-", args.model)   # several models in one session: one file each
        json_path = out / f"{datetime.now(TZ):%Y%m%d-%H%M}-{tag}.json"
        results = []
    state = {"retrieval": None, "results": results}

    def save(res: list[dict]) -> None:
        state["results"] = res
        tmp = json_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(json_path)                   # write-then-rename: never a half-written file

    with httpx.Client(timeout=httpx.Timeout(10.0, read=900.0)) as client:
        retrieval = run_retrieval(client, questions)
        state["retrieval"] = retrieval
        if retrieval:
            print(f"retrieval: hit@1 {retrieval['hit@1']:.0%}, hit@5 {retrieval['hit@5']:.0%}, MRR {retrieval['mrr']:.2f}", flush=True)
        save(results)
        print(f"answers are saved after each one to {json_path}", flush=True)
        if not args.retrieval_only:
            results = run_answers(client, questions, args.modes.split(","), args.model, results, save, think)

    save(results)
    stamp = json_path.stem
    md = report(retrieval, results, args.model)
    (out / f"{stamp}.md").write_text(md, encoding="utf-8")
    print("\n" + md.split("## Every answer")[0])
    print(f"saved {out / stamp}.json and .md")


if __name__ == "__main__":
    main()
