import gzip
import json
import os

import pytest

from realistic_code_bench.problems import Problem
from realistic_code_bench.sandbox import MAX_RESULT_BYTES, accept_result, docker_args
from realistic_code_bench.scoring import aggregate, collect, pass_at_k, write_inputs


@pytest.mark.parametrize("n,c,k,want", [(1, 1, 1, 1.0), (1, 0, 1, 0.0), (10, 3, 1, 0.3), (5, 4, 2, 1.0)])
def test_pass_at_k(n, c, k, want):
    assert pass_at_k(n, c, k) == pytest.approx(want)


def test_docker_args_hardening(tmp_path):
    f = tmp_path / "HumanEval_0_f.json.gz"
    args = docker_args("img:1", f, "rcb-score-x", 2)
    joined = " ".join(args)
    for flag in ["--network none", "--cap-drop ALL", "--security-opt no-new-privileges", "--read-only",
                 "--tmpfs /tmp:rw,exec,size=1g", "--memory 2g", "--memory-swap 2g", "--pids-limit 256",
                 "--rm", "--pull never", "--name rcb-score-x"]:
        assert flag in joined, flag
    assert f"--user {os.getuid()}:{os.getgid()}" in joined
    # the only mount is this one problem, read-only: nothing in the container can write to the host
    mounts = [args[i + 1] for i, a in enumerate(args) if a == "-v"]
    assert mounts == [f"{f}:/in/HumanEval_0_f.json.gz:ro"]
    assert "--privileged" not in joined and "host" not in joined
    assert args[:2] == ["docker", "run"] and "img:1" in args


DOC = {"name": "HumanEval_0_f", "language": "py", "prompt": "", "completions": ["A", "B"], "tests": "T",
       "stop_tokens": []}


def gz(d):
    return gzip.compress(json.dumps(d).encode())


def good():
    return {**{k: v for k, v in DOC.items() if k != "completions"},
            "results": [{"program": "A\nT", "status": "OK"}, {"program": "B\nT", "status": "Exception"}]}


def test_accept_result_valid():
    assert accept_result(gz(good()), DOC)["results"][0]["status"] == "OK"


@pytest.mark.parametrize("change", [
    lambda d: d.update(name="HumanEval_9_other"),
    lambda d: d["results"].pop(),
    lambda d: d["results"][1].update(program="forged\nT"),
    lambda d: d["results"][0].update(status=None),
])
def test_accept_result_rejects_tampering(change):
    d = good()
    change(d)
    assert accept_result(gz(d), DOC) is None


def test_accept_result_rejects_garbage_and_oversize():
    assert accept_result(b"not gzip", DOC) is None
    assert accept_result(gzip.compress(b"x" * (MAX_RESULT_BYTES + 1)), DOC) is None


def test_write_inputs_format(tmp_path):
    p = Problem("HumanEval_0_f", "package f_test", "func TestF(t *testing.T) {}", ["\nfunc"])
    write_inputs("go", [p], [{"name": p.name, "programs": ["PROGRAM"], "modes": ["complete"]}], tmp_path)
    with gzip.open(tmp_path / "HumanEval_0_f.json.gz", "rt") as f:
        d = json.load(f)
    assert d == {"name": "HumanEval_0_f", "language": "go_test.go", "prompt": "", "completions": ["PROGRAM"],
                 "tests": "func TestF(t *testing.T) {}", "stop_tokens": ["\nfunc"]}


def test_collect_reads_results(tmp_path):
    with gzip.open(tmp_path / "HumanEval_3_x.results.json.gz", "wt") as f:
        json.dump({"name": "HumanEval_3_x", "results": [{"status": "OK"}, {"status": "Exception"}]}, f)
    assert collect(tmp_path) == {"HumanEval_3_x": ["OK", "Exception"]}


def test_missing_result_counts_as_failure():
    programs = [{"name": "a", "programs": ["x"], "modes": ["complete"]},
                {"name": "b", "programs": ["y"], "modes": ["continuation"]}]
    s = aggregate(programs, {"a": ["OK"]})
    assert s == {"pass@1": 0.5, "problems": 2, "passed": 1, "complete": 1, "continuation": 1}
