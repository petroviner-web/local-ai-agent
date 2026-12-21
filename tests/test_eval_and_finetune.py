"""The eval checks, and the fine-tuning scripts that copy parts of the agent.

build_data.py and teacher.py keep small copies of agent code (Markdown splitting, the calculator)
and read prompts out of agent/app/*.py. If the agent changes and the copies do not, the training
data quietly stops matching the app. These tests catch that.
"""

import json
from pathlib import Path

import build_data
import pytest
import run_eval
import teacher
from app import loaders, tools

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ eval checks

def test_normalize_numbers():
    assert run_eval.normalize("18.993 i 18 993 i 18,993") == "18993 i 18993 i 18993"
    assert run_eval.normalize("−413") == "-413"


def test_is_correct_needs_every_group():
    groups = [["bge-m3", "bge m3"], ["1024"]]
    assert run_eval.is_correct("Koristimo BGE-M3, vektor ima 1024 broja.", groups)
    assert not run_eval.is_correct("Koristimo bge-m3.", groups)


def test_citation_problems():
    assert run_eval.citation_problems("Tačno [1][2].", source_count=2) == 0
    assert run_eval.citation_problems("Tačno [3] i [n].", source_count=2) == 2


def test_questions_file_is_valid():
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "duplicate question ids"
    for q in questions:
        assert q.get("dynamic") or q["must_include"], q["id"]


# ------------------------------------------------------------------ fine-tuning copies stay in sync

def test_prompts_can_still_be_read_from_the_agent_code():
    cfg = build_data.constants(ROOT / "agent" / "app" / "config.py", {"system_prompt", "chunk_size"}, cls="Settings")
    assert "Serbian" in cfg["system_prompt"]
    rules = build_data.constants(ROOT / "agent" / "app" / "agent.py", {"AGENT_RULES"})["AGENT_RULES"]
    assert "search_documents" in rules
    specs = build_data.constants(ROOT / "agent" / "app" / "tools.py", {"TOOL_SPECS"})["TOOL_SPECS"]
    assert {s["function"]["name"] for s in specs} == {"search_documents", "calculator", "current_datetime", "list_sources"}
    parts = build_data.agent_prompt_parts()
    assert "{now}" in parts["now_line"]


def test_markdown_copy_matches_the_agent():
    text = "intro\n# One\nbody\n```\n# code\n```\n## Two\nmore"
    assert build_data.markdown_blocks(text) == loaders._markdown_blocks(text)


@pytest.mark.parametrize("expression", ["17*23", "sqrt(2)*100", "10/4", "1/0", "9**9**9", "__import__('os')",
                                        "3,5*2", "round(pi, 2)", "log(8, 2)"])
def test_calculator_copy_matches_the_agent(expression):
    assert teacher.calculator(expression) == tools.calculator(expression)


def test_teacher_reads_json_with_unescaped_quotes():
    # Serbian questions quote titles with "...", which a model often forgets to escape inside JSON.
    text = '{"question": "Ko je napisao roman "Na Drini ćuprija"?", "answer": "Ivo Andrić"}'
    assert teacher.json_from(text) == {"question": 'Ko je napisao roman "Na Drini ćuprija"?', "answer": "Ivo Andrić"}


def test_teacher_checks():
    task = {"kind": "calc", "lang": "sr", "expected_tools": ["calculator"], "must_include": [["18993"]]}
    trajectory = [{"role": "system", "content": "..."}, {"role": "user", "content": "Koliko je 487 * 39?"}]
    good = teacher.checks(task, ["calculator"], "487 * 39 = 18.993", trajectory, None)
    assert all(good.values())
    bad = teacher.checks(task, [], "Резултат је 18993 [2].", trajectory, None)
    assert not bad["tools"] and not bad["script"] and not bad["citations"]


def test_calc_tasks_have_the_right_answer():
    import random
    rng = random.Random(1)
    for _ in range(200):
        task = build_data.calc_task(rng, rng.choice(["sr", "en"]))
        result = tools.calculator(task["expression"]).split(" = ")[-1]
        assert any(opt == result or opt == result.rstrip("0").rstrip(".") for opt in task["must_include"][0]) or \
            abs(float(result) - float(task["must_include"][0][0].replace(",", "."))) < 0.01, task
