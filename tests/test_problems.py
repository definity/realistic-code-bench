import pytest

from realistic_code_bench.problems import (
    LANGS, PY_STOP, Problem, load_problems, message, read_problems, rows_to_problems, save_problems,
)


def test_humaneval_row_conversion():
    p = rows_to_problems("py", [{"task_id": "HumanEval/7", "entry_point": "f",
                                 "prompt": 'def f():\n    """x"""\n',
                                 "test": "def check(candidate):\n    assert candidate() == 1\n"}])[0]
    assert p.name == "HumanEval_7_f"
    assert p.prompt.endswith('"""')
    assert p.tests.endswith("check(f)")
    assert p.stop_tokens == PY_STOP


def test_multipl_e_row_conversion():
    p = rows_to_problems("go", [{"name": "HumanEval_0_x", "prompt": "package x_test\n\nfunc x() {\n",
                                 "tests": "func TestX(t *testing.T) {}\n",
                                 "stop_tokens": ["\nfunc", "struct", "\n// ", "\n```"]}])[0]
    assert p.name == "HumanEval_0_x"
    assert p.prompt == "package x_test\n\nfunc x() {"
    assert p.tests == "func TestX(t *testing.T) {}\n"
    assert p.stop_tokens == ["\nfunc", "struct", "\n// ", "\n```", "<file_sep>"]


def test_message_exact():
    assert message("cpp", "int f() {") == (
        "Complete the following C++ function. Reply with the complete function in a "
        "single code block, including any imports and helper functions it needs.\n\n```cpp\nint f() {\n```")


def test_message_strips_prompt():
    assert message("py", "\ndef f():\n    pass\n\n").endswith("```python\ndef f():\n    pass\n```")


def test_langs_table():
    assert set(LANGS) == {"py", "cpp", "go"}
    assert LANGS["go"].evaluator == "go_test.go"
    assert (LANGS["py"].count, LANGS["cpp"].count, LANGS["go"].count) == (164, 161, 154)


def test_save_and_read_problems_roundtrip(tmp_path):
    probs = [Problem("HumanEval_0_x", "def x():", "\ncheck(x)", ["\ndef"])]
    path = tmp_path / "problems_py.json"
    save_problems(path, "py", probs)
    assert read_problems(path) == probs


def test_load_problems_uses_cache(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from realistic_code_bench import problems as mod

    lang = LANGS["cpp"]
    cached = tmp_path / lang.repo / lang.revision / f"{lang.config}.parquet"
    cached.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"name": "HumanEval_0_a", "prompt": "int a() {\n",
                                          "tests": "}\n", "stop_tokens": ["\n}"]}]), cached)
    monkeypatch.setattr(mod, "_download", lambda url, dest: pytest.fail("should not download"))
    assert [p.name for p in load_problems("cpp", tmp_path)] == ["HumanEval_0_a"]


@pytest.mark.network
@pytest.mark.parametrize("lang,count", [("py", 164), ("cpp", 161), ("go", 154)])
def test_real_counts(lang, count, tmp_path):
    assert len(load_problems(lang, tmp_path)) == count
