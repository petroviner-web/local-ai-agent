"""Put several eval runs (run_eval.py .json files) side by side: one column per run.

    python -I eval/compare_runs.py data/eval/A.json data/eval/B.json [...] [--names base,student,4b]

Used in phase 6 to compare the base model, the fine-tuned student and the bigger model on the
same questions. Only answers present in every run are compared, so an interrupted run cannot
make one model look better. Prints Markdown, so the output can go straight into the docs.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path


def pct(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{100 * sum(values) / len(values):.0f}% ({sum(values)}/{len(values)})" if values else "-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--names", default="")
    ap.add_argument("--mode", default="agent")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    names = args.names.split(",") if args.names else [Path(r).stem for r in args.runs]
    runs = []
    for path in args.runs:
        results = json.loads(Path(path).read_text(encoding="utf-8"))["results"]
        runs.append({r["id"]: r for r in results if r["mode"] == args.mode})
    common = [qid for qid in runs[0] if all(qid in r for r in runs)]
    cats = list(dict.fromkeys(runs[0][q]["category"] for q in common))

    head = "| | " + " | ".join(names) + " |\n|---|" + "---|" * len(names)
    print(f"{len(common)} questions in every run, mode {args.mode}\n")
    print(head)
    rows = {
        "correct": lambda r: [r[q]["correct"] for q in common],
        "right tool": lambda r: [r[q]["tool_ok"] for q in common],
        "right source found": lambda r: [r[q]["source_ok"] for q in common],
        "answers with fake citations": lambda r: [r[q]["bad_citations"] > 0 for q in common],
    }
    for label, get in rows.items():
        print(f"| {label} | " + " | ".join(pct(get(r)) for r in runs) + " |")
    print("| median seconds | " + " | ".join(f"{statistics.median(r[q]['seconds'] for q in common):.0f}" for r in runs) + " |")
    print("| total minutes | " + " | ".join(f"{sum(r[q]['seconds'] for q in common) / 60:.0f}" for r in runs) + " |")

    print("\nCorrect by category\n")
    print(head)
    for c in cats:
        ids = [q for q in common if runs[0][q]["category"] == c]
        print(f"| {c} ({len(ids)}) | " + " | ".join(pct([r[q]["correct"] for q in ids]) for r in runs) + " |")

    print("\nQuestions where the runs disagree\n")
    print("| id | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for q in common:
        marks = [runs[i][q]["correct"] for i in range(len(runs))]
        if len(set(marks)) > 1:
            print(f"| {q} | " + " | ".join("✅" if m else "❌" for m in marks) + " |")


if __name__ == "__main__":
    main()
