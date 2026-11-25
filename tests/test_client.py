import asyncio
import json

import pytest

from realistic_code_bench import client
from realistic_code_bench.client import RequestFailed, RequestSettings, load_checkpoint, run_languages
from realistic_code_bench.problems import PY_STOP, Problem

from fakeserver import FakeServer, chat_reply, read_jsonl


def probs(n):
    return [Problem(f"HumanEval_{i}_f{i}", f"def f{i}():", "", PY_STOP) for i in range(n)]


def run(server, run_dir, settings, problems=None, langs=("py",)):
    async def go():
        async with server.running() as base:
            return await run_languages(base + "/v1", "m", list(langs),
                                       {l: problems or probs(3) for l in langs}, run_dir, settings)
    return asyncio.run(go())


def test_body_omits_unset_sampling(tmp_path):
    srv = FakeServer()
    run(srv, tmp_path, RequestSettings(max_tokens=100), probs(1))
    body = srv.bodies[0]
    assert body["max_tokens"] == 100 and body["n"] == 1 and body["model"] == "m"
    assert "temperature" not in body and "top_p" not in body
    assert body["messages"] == [{"role": "user", "content": body["messages"][0]["content"]}]
    assert body["messages"][0]["content"].startswith("Complete the following Python function.")


def test_body_includes_given_sampling_and_extra_body(tmp_path):
    srv = FakeServer()
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    run(srv, tmp_path, RequestSettings(max_tokens=100, temperature=0.2, extra_body=extra), probs(1))
    assert srv.bodies[0]["temperature"] == 0.2
    assert srv.bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    monkeypatch.setattr(client, "RETRY_DELAYS", (0, 0, 0))


def is_f2(body):
    return "def f2():" in body["messages"][0]["content"]


def test_resume_after_failure(tmp_path):
    # problem 2 keeps failing: retries run out and the run stops, keeping what finished
    failing = FakeServer(reply=lambda body, n: (500, {"error": "boom"}) if is_f2(body) else chat_reply())
    s = RequestSettings(max_tokens=10, concurrency=1)
    with pytest.raises(RequestFailed, match="HTTP 500"):
        run(failing, tmp_path, s, probs(5))
    done = read_jsonl(tmp_path / "answers_py.partial.jsonl")
    assert len(done) == 2
    assert sum(is_f2(b) for b in failing.bodies) == 1 + len(client.RETRY_DELAYS)
    healthy = FakeServer()
    run(healthy, tmp_path, s, probs(5))
    assert len(healthy.bodies) == 3
    final = read_jsonl(tmp_path / "answers_py.jsonl")
    assert [r["name"] for r in final] == [p.name for p in probs(5)]
    assert not (tmp_path / "answers_py.partial.jsonl").exists()


def test_torn_and_nul_lines_skipped(tmp_path):
    path = tmp_path / "answers_py.partial.jsonl"
    good = json.dumps({"name": "a", "completions": [], "completion_tokens": 1, "elapsed_total": 7})
    path.write_text(good + "\n" + good[:20] + "\n" + "\x00\x00\x00\n")
    records, elapsed = load_checkpoint(path)
    assert list(records) == ["a"] and elapsed == 7
    assert "elapsed_total" not in records["a"]


def test_stats_count_limit_and_empty(tmp_path):
    replies = {1: chat_reply(finish="length", content=None), 2: chat_reply(), 3: chat_reply()}
    srv = FakeServer(reply=lambda body, n: replies[n])
    stats = run(srv, tmp_path, RequestSettings(max_tokens=10, concurrency=1))["py"]
    assert stats["finish_length"] == 1 and stats["empty_content"] == 1
    assert stats["samples"] == 3 and stats["problems"] == 3
    assert stats["completion_tokens"] == 30 and stats["tokens_per_sample"] == 10
    saved = json.loads((tmp_path / "stats_py.json").read_text())
    assert saved == stats


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_reasoning_chars_from_either_field(tmp_path, field):
    srv = FakeServer(reply=lambda body, n: chat_reply(**{field: "abcde"}))
    run(srv, tmp_path, RequestSettings(max_tokens=10), probs(1))
    assert read_jsonl(tmp_path / "answers_py.jsonl")[0]["completions"][0]["reasoning_chars"] == 5


def test_languages_run_together(tmp_path):
    srv = FakeServer()
    out = run(srv, tmp_path, RequestSettings(max_tokens=10), probs(2), langs=("py", "go"))
    assert set(out) == {"py", "go"} and len(srv.bodies) == 4


def test_rerun_after_completion_reuses_answers(tmp_path):
    s = RequestSettings(max_tokens=10)
    run(FakeServer(), tmp_path, s, probs(2))
    again = FakeServer()
    run(again, tmp_path, s, probs(4))
    assert len(again.bodies) == 2
    assert [r["name"] for r in read_jsonl(tmp_path / "answers_py.jsonl")] == [p.name for p in probs(4)]


@pytest.mark.parametrize("transient", [(500, {"error": "boom"}), (503, "busy"), (429, {"error": "slow down"}),
                                       ("drop", None)])
def test_transient_errors_retried(tmp_path, transient):
    srv = FakeServer(reply=lambda body, n: transient if n in (2, 3) else chat_reply())
    run(srv, tmp_path, RequestSettings(max_tokens=10, concurrency=1), probs(3))
    assert len(read_jsonl(tmp_path / "answers_py.jsonl")) == 3 and len(srv.bodies) == 5


def test_client_errors_not_retried(tmp_path):
    srv = FakeServer(reply=lambda body, n: (400, {"error": "prompt too long"}) if is_f2(body) else chat_reply())
    with pytest.raises(RequestFailed, match="HTTP 400"):
        run(srv, tmp_path, RequestSettings(max_tokens=10, concurrency=1), probs(3))
    assert sum(is_f2(b) for b in srv.bodies) == 1
