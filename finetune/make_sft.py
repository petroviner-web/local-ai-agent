"""Phase 6, step 3: turn the kept teacher runs into a training file. Runs on this PC, stdlib only.

    python -I finetune/make_sft.py

Reads  data/finetune/runs.jsonl   (teacher.py output; only runs with "kept": true are used)
       data/finetune/prompts.json (the agent's tool descriptions, so the student sees the same tools)
Writes data/finetune/sft_train.jsonl and sft_val.jsonl, one conversation per line:
       {"id": ..., "kind": ..., "messages": [system, user, assistant(tool_calls), tool, ..., assistant], "tools": [...]}

This is the "messages + tools" format that Hugging Face chat templates understand, so the training
script renders it with Qwen3's own template: the student learns exactly the tokens Ollama will feed it.

Validation split: 5% of the runs, picked per kind, so every kind (kb, quiz, calc...) is in both files.
The real test is still eval/run_eval.py on held-out questions; the val file only shows over-fitting.
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "finetune"
VAL_SHARE = 0.05
PUBLIC_PREFIXES = ("inbox/library/", "inbox/quiz/")


def private_leak(messages: list[dict]) -> str | None:
    """Last safety net before anything is uploaded: every cited source must be a public file."""
    for m in messages:
        if m["role"] == "tool":
            for src in re.findall(r"^\[\d+\] (\S+)", m["content"], re.M):
                if not src.startswith(PUBLIC_PREFIXES):
                    return src
    return None


def main() -> None:
    prompts = json.loads((DATA / "prompts.json").read_text(encoding="utf-8"))
    tools = prompts["tool_specs"]
    runs = [json.loads(line) for line in (DATA / "runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = {}
    for r in runs:
        if r.get("kept"):
            kept[r["id"]] = r                      # a task run twice: the last kept run wins
    rows, leaks = [], 0
    for r in kept.values():
        if src := private_leak(r["trajectory"]):
            leaks += 1
            print(f"  skipped {r['id']}: non-public source {src}")
            continue
        rows.append({"id": r["id"], "kind": r["kind"], "lang": r["lang"], "messages": r["trajectory"], "tools": tools})

    rng = random.Random(42)
    by_kind: dict[str, list[dict]] = {}
    for row in rows:
        by_kind.setdefault(row["kind"], []).append(row)
    train, val = [], []
    for kind_rows in by_kind.values():
        rng.shuffle(kind_rows)
        n_val = max(1, round(len(kind_rows) * VAL_SHARE)) if len(kind_rows) >= 10 else 0
        val += kind_rows[:n_val]
        train += kind_rows[n_val:]
    rng.shuffle(train)

    for name, part in (("sft_train.jsonl", train), ("sft_val.jsonl", val)):
        with (DATA / name).open("w", encoding="utf-8", newline="\n") as f:
            for row in part:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    chars = sorted(sum(len(m.get("content") or "") for m in r["messages"]) for r in rows)
    print(f"{len(runs)} runs, {len(kept)} kept, {leaks} skipped as non-public -> train {len(train)}, val {len(val)}")
    print("per kind: " + ", ".join(f"{k} {n}" for k, n in sorted(Counter(r["kind"] for r in rows).items())))
    print("languages: " + ", ".join(f"{k} {n}" for k, n in Counter(r["lang"] for r in rows).items()))
    if chars:
        print(f"conversation length in characters: median {chars[len(chars) // 2]}, max {chars[-1]} "
              f"(about 3.5 characters per token; the agent's context is 4096 tokens)")
    print(f"upload these two files to the training notebook: {DATA / 'sft_train.jsonl'}, {DATA / 'sft_val.jsonl'}")


if __name__ == "__main__":
    main()
