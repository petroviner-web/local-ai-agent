"""The agent's calculator: right answers, and no way to run code through it.

The model (or a document it read) chooses the expression, so the calculator must treat it as
untrusted input. That is why it walks the parsed expression instead of calling eval().
"""

import pytest
from app.tools import calculator


@pytest.mark.parametrize("expression, result", [
    ("17*23", "391"),
    ("2+3*4", "14"),
    ("(2+3)*4", "20"),
    ("10/4", "2.5"),
    ("7//2", "3"),
    ("2**10", "1024"),
    ("sqrt(1764)", "42"),
    ("-5+2", "-3"),
    ("2.0*3", "6"),            # whole floats are shown as integers
    ("3,5*2", "7"),            # Serbian decimal comma
    ("6×7", "42"),             # symbols people type
    ("84÷2", "42"),
    ("2^3", "8"),
    ("round(pi, 2)", "3.14"),  # the comma separates arguments here (this test found a real bug)
    ("log(8, 2)", "3"),
    ("1,5+1,5", "3"),
])
def test_arithmetic(expression, result):
    assert calculator(expression) == f"{expression} = {result}"


@pytest.mark.parametrize("attack", [
    "__import__('os').system('echo hacked')",
    "open('/etc/passwd').read()",
    "(1).__class__.__bases__",
    "[x for x in range(10)]",
    "lambda: 1",
    "exec('1')",
    "a + 1",
])
def test_code_is_never_run(attack):
    assert calculator(attack).startswith("Error")


def test_huge_power_is_refused():
    # 9**9**9 has ~370 million digits: computing it would freeze the server
    assert "too large" in calculator("9**9**9")


def test_division_by_zero_is_an_error_not_a_crash():
    assert calculator("1/0").startswith("Error")
