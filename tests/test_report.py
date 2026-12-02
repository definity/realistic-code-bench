import json

from realistic_code_bench.report import method, table


def make_run(d, label, scores, stats, run_extra=None):
    d.mkdir()
    run = {"label": label, "mode": "endpoint", "model": "m", "endpoint": "http://h:8000/v1",
           "request": {"max_tokens": 32768, "temperature": None, "n": 1, "extra_body": None},
           "languages": list(scores), "server_info": {"kind": "vllm", "version": "0.34.0"},
           "datasets": {"py": {"repo": "openai/openai_humaneval", "revision": "7dce605"},
                        "cpp": {"repo": "nuprl/MultiPL-E", "config": "humaneval-cpp", "revision": "28441b6"}},
           **(run_extra or {})}
    (d / "run.json").write_text(json.dumps(run))
    (d / "scores.json").write_text(json.dumps(scores))
    for lang, st in stats.items():
        (d / f"stats_{lang}.json").write_text(json.dumps(st))
    return d


def st(samples, tokens, length, elapsed, empty=0):
    return {"problems": samples, "samples": samples, "completion_tokens": tokens,
            "tokens_per_sample": tokens // samples, "finish_length": length, "empty_content": empty,
            "elapsed_s": elapsed}


def sc(p, problems, passed, complete, cont):
    return {"pass@1": p, "problems": problems, "passed": passed, "complete": complete, "continuation": cont}


def two_runs(tmp_path):
    a = make_run(tmp_path / "a", "base", {"py": sc(0.982, 164, 161, 164, 0), "cpp": sc(0.925, 161, 149, 160, 1)},
                 {"py": st(164, 164 * 3000, 0, 3600), "cpp": st(161, 161 * 5000, 1, 7200, empty=2)})
    b = make_run(tmp_path / "b", "tuned", {"py": sc(0.988, 164, 162, 164, 0), "cpp": sc(0.901, 161, 145, 161, 0)},
                 {"py": st(164, 164 * 4000, 0, 1500), "cpp": st(161, 161 * 7000, 2, 1500)})
    return a, b


def test_table_rows(tmp_path):
    a, b = two_runs(tmp_path)
    lines = table([a, b]).splitlines()
    assert lines[0] == "| Run | Python | C++ | Go | Tokens/answer | Limit hits | Empty | Complete / continuation | Wall clock |"
    assert lines[2] == "| base | 98.2% | 92.5% | – | 3,991 | 1 | 2 | 324 / 1 | 2.0 h |"
    assert lines[3] == "| tuned | 98.8% | 90.1% | – | 5,486 | 2 | 0 | 325 / 0 | 25 min |"


def test_table_two_runs_has_delta(tmp_path):
    a, b = two_runs(tmp_path)
    assert table([a, b]).splitlines()[4] == "| Δ (points) | +0.6 | -2.4 | – |  |  |  |  |  |"


def test_table_three_runs_no_delta(tmp_path):
    a, b = two_runs(tmp_path)
    c = make_run(tmp_path / "c", "c", {"py": sc(0.5, 164, 82, 164, 0)}, {"py": st(164, 164, 0, 60)})
    assert "Δ" not in table([a, b, c])


def test_method_unset_temperature_says_defaults(tmp_path):
    a, _ = two_runs(tmp_path)
    text = method(a)
    assert "the server's defaults for this model" in text
    assert "up to 32,768 new tokens" in text
    assert "Complete the following" in text and "vLLM 0.34.0" in text
    assert "openai/openai_humaneval" in text and "nuprl/MultiPL-E" in text


def test_method_reports_tokens_and_limit_hits(tmp_path):
    a, _ = two_runs(tmp_path)
    assert "averaged 3,991 tokens" in method(a) and "1 of 325 reached the limit" in method(a)
    assert "2 were empty" in method(a)


def test_table_and_method_without_empty_count(tmp_path):
    # runs from before empty_content was recorded
    s = st(164, 164, 0, 60)
    del s["empty_content"]
    d = make_run(tmp_path / "old", "old", {"py": sc(0.5, 164, 82, 164, 0)}, {"py": s})
    assert "| old | 50.0% | – | – | 1 | 0 | – | 164 / 0 | 1 min |" in table([d])
    assert "were empty" not in method(d)


def test_method_command_includes_model_revision(tmp_path):
    launch = {"serve_args": ["--dtype", "bfloat16"], "host_args": [], "model_arg": "org/m",
              "revision": "abc1234", "image": "vllm/vllm-openai:v0.34.0"}
    d = make_run(tmp_path / "v", "v", {"py": sc(0.9, 164, 148, 164, 0)}, {"py": st(164, 164, 0, 60)},
                 {"mode": "vllm", "launch": launch})
    serve_block = method(d).split("```bash")[1].split("```")[0]
    assert "--revision abc1234" in serve_block


def test_method_command_omits_revision_for_local_model(tmp_path):
    launch = {"serve_args": [], "host_args": [], "model_arg": "/model", "revision": "abc1234",
              "image": "vllm/vllm-openai:v0.34.0"}
    d = make_run(tmp_path / "v", "v", {"py": sc(0.9, 164, 148, 164, 0)}, {"py": st(164, 164, 0, 60)},
                 {"mode": "vllm", "launch": launch})
    assert "--revision" not in method(d).split("```bash")[1].split("```")[0]


def test_method_lists_host_args_separately(tmp_path):
    launch = {"command": "vllm serve org/m --served-model-name bench --port 8000 --dtype bfloat16 --gpu-memory-utilization 0.85",
              "serve_args": ["--dtype", "bfloat16"], "host_args": ["--gpu-memory-utilization", "0.85"],
              "model_arg": "org/m", "image": "vllm/vllm-openai:v0.34.0"}
    d = make_run(tmp_path / "v", "v", {"py": sc(0.9, 164, 148, 164, 0)}, {"py": st(164, 164, 0, 60)},
                 {"mode": "vllm", "launch": launch,
                  "request": {"max_tokens": 4096, "temperature": 0.2, "n": 1, "extra_body": None}})
    text = method(d)
    serve_block = text.split("```bash")[1].split("```")[0]
    assert "--dtype bfloat16" in serve_block and "gpu-memory-utilization" not in serve_block
    assert "`--gpu-memory-utilization 0.85`" in text and "does not change outputs" in text
    assert "temperature 0.2" in text


def test_method_answers_per_problem_wording(tmp_path):
    a, _ = two_runs(tmp_path)
    assert "1 answer per problem" in method(a)
    run = json.loads((a / "run.json").read_text())
    run["request"]["n"] = 4
    (a / "run.json").write_text(json.dumps(run))
    assert "4 answers per problem" in method(a)
