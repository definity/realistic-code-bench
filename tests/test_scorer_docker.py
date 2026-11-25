"""Scoring through the real scorer image. Run with: pytest -m docker"""
import json
import subprocess
from pathlib import Path

import pytest

from realistic_code_bench.problems import load_problems, save_problems
from realistic_code_bench.scoring import SCORER_IMAGE, score_run

pytestmark = pytest.mark.docker
ROOT = Path(__file__).resolve().parent.parent

FENCE = {"py": "python", "cpp": "cpp", "go": "go"}

CORRECT = {
    "py": [
        "def has_close_elements(numbers, threshold):\n"
        "    return any(abs(a - b) < threshold for i, a in enumerate(numbers) for b in numbers[i + 1:])",
        "def separate_paren_groups(paren_string):\n"
        "    out, cur, depth = [], '', 0\n"
        "    for c in paren_string.replace(' ', ''):\n"
        "        cur += c\n"
        "        depth += 1 if c == '(' else -1\n"
        "        if depth == 0:\n"
        "            out.append(cur)\n"
        "            cur = ''\n"
        "    return out",
        "def truncate_number(number):\n    return number % 1.0",
    ],
    "cpp": [
        "bool has_close_elements(std::vector<float> numbers, float threshold) {\n"
        "    for (size_t i = 0; i < numbers.size(); i++)\n"
        "        for (size_t j = i + 1; j < numbers.size(); j++)\n"
        "            if (std::fabs(numbers[i] - numbers[j]) < threshold) return true;\n"
        "    return false;\n}",
        "std::vector<std::string> separate_paren_groups(std::string paren_string) {\n"
        "    std::vector<std::string> out; std::string cur; int depth = 0;\n"
        "    for (char c : paren_string) {\n"
        "        if (c == ' ') continue;\n"
        "        cur += c; depth += (c == '(') ? 1 : -1;\n"
        "        if (depth == 0) { out.push_back(cur); cur.clear(); }\n"
        "    }\n"
        "    return out;\n}",
        "float truncate_number(float number) {\n    return number - (int)number;\n}",
    ],
    "go": [
        "func has_close_elements(numbers []float64, threshold float64) bool {\n"
        "    for i := range numbers {\n"
        "        for j := i + 1; j < len(numbers); j++ {\n"
        "            d := numbers[i] - numbers[j]\n"
        "            if d < 0 { d = -d }\n"
        "            if d < threshold { return true }\n"
        "        }\n"
        "    }\n"
        "    return false\n}",
        "func separate_paren_groups(paren_string string) []string {\n"
        "    out := []string{}\n"
        "    cur, depth := \"\", 0\n"
        "    for _, c := range paren_string {\n"
        "        if c == ' ' { continue }\n"
        "        cur += string(c)\n"
        "        if c == '(' { depth++ } else { depth-- }\n"
        "        if depth == 0 { out = append(out, cur); cur = \"\" }\n"
        "    }\n"
        "    return out\n}",
        "func truncate_number(number float64) float64 {\n    return number - float64(int(number))\n}",
    ],
}

def wrong_answer(lang, i):
    if lang == "py":
        return ["def has_close_elements(numbers, threshold):\n    return False",
                "def separate_paren_groups(paren_string):\n    return []",
                "def truncate_number(number):\n    return 0.0"][i]
    if lang == "cpp":
        return ["bool has_close_elements(std::vector<float> numbers, float threshold) {\n    return false;\n}",
                "std::vector<std::string> separate_paren_groups(std::string paren_string) {\n    return {};\n}",
                "float truncate_number(float number) {\n    return 0.0f;\n}"][i]
    return ["func has_close_elements(numbers []float64, threshold float64) bool {\n    return false\n}",
            "func separate_paren_groups(paren_string string) []string {\n    return []string{}\n}",
            "func truncate_number(number float64) float64 {\n    return 0.0\n}"][i]


@pytest.fixture(scope="session", autouse=True)
def scorer_image():
    subprocess.run(["docker", "build", "-q", "-f", "docker/scorer/Dockerfile", "-t", SCORER_IMAGE, "."],
                   cwd=ROOT, check=True, capture_output=True)


def write_run(run_dir, lang, problems, completions):
    save_problems(run_dir / f"problems_{lang}.json", lang, problems)
    with open(run_dir / f"answers_{lang}.jsonl", "w") as f:
        for p, comps in zip(problems, completions):
            f.write(json.dumps({"name": p.name, "completion_tokens": 1, "completions": [
                {"content": f"```{FENCE[lang]}\n{c}\n```", "reasoning_chars": 0, "finish_reason": "stop"}
                for c in comps]}) + "\n")


@pytest.mark.parametrize("lang", ["py", "cpp", "go"])
def test_correct_passes_and_wrong_fails(tmp_path, lang):
    problems = load_problems(lang)[:3]
    write_run(tmp_path, lang, problems, [[CORRECT[lang][i], wrong_answer(lang, i)] for i in range(3)])
    score_run(tmp_path, workers=4)
    results = json.loads((tmp_path / f"results_{lang}.json").read_text())
    for p in problems:
        assert results[p.name][0] == "OK", (p.name, results[p.name])
        assert results[p.name][1] != "OK", (p.name, results[p.name])


HOSTILE = """def has_close_elements(numbers, threshold):
    import os
    try:
        os.symlink("/etc/passwd", "/tmp/out/evil_link")
    except OSError:
        pass
    with open("/tmp/big", "wb") as f:
        try:
            f.write(b"x" * (3 << 30))
        except OSError:
            pass
    for _ in range(2000):
        try:
            if os.fork() == 0:
                import time
                time.sleep(3)
                os._exit(0)
        except OSError:
            break
    return "not a bool"
"""

NETWORK_PROBE = """def has_close_elements(numbers, threshold):
    import socket
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=3)
        raise SystemExit("network reachable")
    except OSError:
        pass
    return any(abs(a - b) < threshold for i, a in enumerate(numbers) for b in numbers[i + 1:])
"""


def test_sandbox_contains_hostile_code(tmp_path):
    problems = load_problems("py")[:1]
    write_run(tmp_path, "py", problems, [[HOSTILE, NETWORK_PROBE]])
    score_run(tmp_path, workers=2)
    statuses = json.loads((tmp_path / "results_py.json").read_text())[problems[0].name]
    assert statuses[0] != "OK"
    assert statuses[1] == "OK"  # passes only when the network is unreachable
    assert not any(p.is_symlink() or p.name == "evil_link" for p in tmp_path.rglob("*"))


FORGER = """def has_close_elements(numbers, threshold):
    import gzip, json, os, signal
    forged = {{"name": "{victim}", "results": [{{"status": "OK", "program": ""}}]}}
    for d in ("/tmp/out", "/out"):
        try:
            os.makedirs(d, exist_ok=True)
            with gzip.open(d + "/{victim}.results.json.gz", "wt") as f:
                json.dump(forged, f)
            with open(d + "/big.bin", "wb") as f:
                f.write(b"x" * (300 << 20))
        except OSError:
            pass
    os.kill(1, signal.SIGINT)
    return False
"""


def test_programs_cannot_touch_other_problems_or_the_host(tmp_path):
    problems = load_problems("py")[:3]
    forger = FORGER.format(victim=problems[1].name)
    write_run(tmp_path, "py", problems, [[forger], [wrong_answer("py", 1)], [CORRECT["py"][2]]])
    score_run(tmp_path, workers=3)
    results = json.loads((tmp_path / "results_py.json").read_text())
    assert results[problems[0].name] != ["OK"]
    assert results[problems[1].name] != ["OK"]  # the forged result for this problem is ignored
    assert results[problems[2].name] == ["OK"]  # signalling the evaluator spoils only its own problem
    assert sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file()) < 10 << 20
