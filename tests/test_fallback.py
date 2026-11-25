from realistic_code_bench.fallback import (
    align_to_prompt, continuation, extract_code, stop_at, strip_chat_artifacts,
)
from realistic_code_bench.problems import PY_STOP

GO_STOP = ["\nfunc", "struct", "\n// ", "\n```", "<file_sep>"]
CPP_STOP = ["\n}", "<file_sep>"]


def test_think_block_removed():
    assert extract_code(strip_chat_artifacts("<think>x</think>\n```go\nreturn 1\n```")) == "return 1"


def test_orphan_think_close():
    assert strip_chat_artifacts("plan...</think>\ncode") == "code"


def test_unclosed_think_is_empty():
    assert strip_chat_artifacts("<think>never finished") == ""


def test_channel_thought_removed():
    assert strip_chat_artifacts("<|channel>thought\nhmm<channel|>ans<turn|>") == "ans"


def test_assistant_marker_cut():
    assert strip_chat_artifacts("<|im_start|>assistant\nhi<|im_end|>") == "hi"


def test_extract_without_fences_drops_stray_fence_lines():
    assert extract_code("```\nreturn 1") == "return 1"


def test_stop_at_first_token():
    assert stop_at("a\n}\nb\nfunc", ["\nfunc", "\n}"]) == "a"


def test_python_body_only_continuation():
    prompt = 'def f(x):\n    """doc"""'
    assert continuation(prompt, "```python\nreturn x + 1\n```", PY_STOP) == prompt + "\n    return x + 1"


def test_python_flush_left_first_line_indented():
    prompt = 'def f(s):\n    """doc"""'
    out = align_to_prompt("result = []\n    for c in s:\n        result.append(c)", prompt)
    assert out.splitlines()[:2] == ["    result = []", "    for c in s:"]


def test_python_rewrite_skips_signature_and_docstring():
    prompt = 'def f(x):\n    """doc"""'
    code = 'import math\n\ndef f(x):\n    """doc"""\n    return math.floor(x)'
    assert align_to_prompt(code, prompt) == "    import math\n    return math.floor(x)"


def test_go_full_rewrite_continues_after_signature():
    prompt = "package f_test\n\nfunc f(x int) int {"
    out = continuation(prompt, "func f(x int) int {\nreturn x\n}", GO_STOP)
    assert out == prompt + "\n    return x\n}"


def test_cpp_missing_close_brace_added():
    assert align_to_prompt("return x;", "int f(int x) {") == "    return x;\n}"


def test_cpp_continuation_cut_at_stop_token():
    prompt = "int f(int x) {"
    assert continuation(prompt, "```cpp\nreturn x;\n```", CPP_STOP) == prompt + "\n    return x;"


def test_control_tokens_removed():
    assert align_to_prompt("return x;\u3008|PAD|\u3009", "int f(int x) {") == "    return x;\n}"


def test_leaked_tool_call_markup_removed():
    assert align_to_prompt("return x;<tool_call>junk", "int f(int x) {") == "    return x;\n}"
