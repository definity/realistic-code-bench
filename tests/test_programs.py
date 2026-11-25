from realistic_code_bench.problems import PY_STOP, Problem
from realistic_code_bench.programs import build_program

PROB = Problem("HumanEval_0_f", 'def f(x):\n    """doc"""', "\ncheck(f)", PY_STOP)


def test_complete_answer():
    program, mode = build_program(PROB, "py", "```python\ndef f(x):\n    return x\n```")
    assert mode == "complete"
    assert "def f(x):\n    return x" in program


def test_body_only_answer_is_continuation():
    program, mode = build_program(PROB, "py", "```python\nreturn x\n```")
    assert mode == "continuation"
    assert program == PROB.prompt + "\n    return x"


def test_empty_answer_is_bare_prompt():
    program, mode = build_program(PROB, "py", "")
    assert (program, mode) == (PROB.prompt, "continuation")


def test_unfenced_answer_with_think_block():
    program, mode = build_program(PROB, "py", "<think>hmm</think>\ndef f(x):\n    return 2 * x")
    assert mode == "complete" and "<think>" not in program and "return 2 * x" in program
