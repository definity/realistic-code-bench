import json
import threading
import asyncio

import pytest

from realistic_code_bench import cli
from realistic_code_bench.problems import PY_STOP, Problem

from fakeserver import FakeServer

MODELS = {"data": [{"id": "m", "max_model_len": 65536}]}


def fake_problems(lang, cache_dir=None):
    return [Problem(f"HumanEval_{i}_f", "def f():", "", PY_STOP) for i in range(4)]


@pytest.fixture
def server(monkeypatch):
    """A fake vLLM-like server running in a background thread for the CLI's own event loops."""
    monkeypatch.setattr(cli, "load_problems", fake_problems)
    srv = FakeServer(routes={"GET /v1/models": (200, MODELS), "GET /version": (200, {"version": "0.34.0"})})
    loop = asyncio.new_event_loop()
    ready, stop = threading.Event(), None

    def run():
        nonlocal stop
        asyncio.set_event_loop(loop)
        stop = asyncio.Event()

        async def main():
            async with srv.running():
                ready.set()
                await stop.wait()
        loop.run_until_complete(main())

    t = threading.Thread(target=run, daemon=True)
    t.start()
    ready.wait(5)
    yield srv
    loop.call_soon_threadsafe(stop.set)
    t.join(5)


def base_args(srv, out, *extra):
    return ["run", "--endpoint", srv.base, "--model", "m", "--out", str(out), "--languages", "py",
            "--max-tokens", "100", "--no-score", *extra]


def test_endpoint_run_writes_run_dir(server, tmp_path):
    out = tmp_path / "run"
    assert cli.main(base_args(server, out, "--limit", "2")) == 0
    run = json.loads((out / "run.json").read_text())
    assert run["model"] == "m" and run["endpoint"] == server.base + "/v1" and run["mode"] == "endpoint"
    assert run["server_info"]["kind"] == "vllm" and run["limit"] == 2 and run["finished"]
    assert len((out / "answers_py.jsonl").read_text().splitlines()) == 2
    assert len(json.loads((out / "problems_py.json").read_text())) == 2


def test_rerun_with_different_settings_refused(server, tmp_path, capsys):
    out = tmp_path / "run"
    assert cli.main(base_args(server, out, "--limit", "1")) == 0
    args = base_args(server, out, "--limit", "1")
    args[args.index("--max-tokens") + 1] = "200"
    assert cli.main(args) == 2
    err = capsys.readouterr().err
    assert "different settings" in err and "max_tokens: 100 → 200" in err


def test_rerun_with_larger_limit_allowed(server, tmp_path):
    out = tmp_path / "run"
    assert cli.main(base_args(server, out, "--limit", "1")) == 0
    assert cli.main(base_args(server, out, "--limit", "3")) == 0
    assert len((out / "answers_py.jsonl").read_text().splitlines()) == 3


def test_api_key_not_saved(server, tmp_path):
    out = tmp_path / "run"
    assert cli.main(base_args(server, out, "--limit", "1", "--api-key", "sk-secret-123")) == 0
    assert "sk-secret-123" not in "".join(p.read_text() for p in out.glob("*.json*"))


def test_endpoint_mode_requires_max_tokens(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "--endpoint", "http://h:1", "--model", "m", "--out", str(tmp_path / "r")])
    assert e.value.code == 2 and "--max-tokens" in capsys.readouterr().err


def test_temperature_and_extra_body_forwarded(server, tmp_path):
    out = tmp_path / "run"
    assert cli.main(base_args(server, out, "--limit", "1", "--temperature", "0.2",
                              "--extra-body", '{"chat_template_kwargs": {"enable_thinking": false}}')) == 0
    body = server.bodies[-1]
    assert body["temperature"] == 0.2 and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert json.loads((out / "run.json").read_text())["request"]["temperature"] == 0.2


def test_report_command_prints_table(server, tmp_path, capsys):
    out = tmp_path / "run"
    cli.main(base_args(server, out, "--limit", "1"))
    (out / "scores.json").write_text(json.dumps({"py": {"pass@1": 1.0, "problems": 1, "passed": 1,
                                                        "complete": 1, "continuation": 0}}))
    capsys.readouterr()
    assert cli.main(["report", str(out)]) == 0
    assert "| run | 100.0% |" in capsys.readouterr().out


def test_rerun_with_smaller_limit_refused(server, tmp_path, capsys):
    out = tmp_path / "run"
    assert cli.main(base_args(server, out, "--limit", "3")) == 0
    assert cli.main(base_args(server, out, "--limit", "1")) == 2
    assert "limit: 3 → 1" in capsys.readouterr().err
    assert len((out / "answers_py.jsonl").read_text().splitlines()) == 3


def test_failed_request_explains_resume(server, tmp_path, capsys, monkeypatch):
    from realistic_code_bench import client
    monkeypatch.setattr(client, "RETRY_DELAYS", ())
    server.reply = lambda body, n: (400, {"error": "bad"})
    assert cli.main(base_args(server, tmp_path / "run", "--limit", "1")) == 1
    err = capsys.readouterr().err
    assert "HTTP 400" in err and "rerun the same command to resume" in err


def test_vllm_run_without_runner_image_names_setup_command(tmp_path, capsys, monkeypatch):
    calls = []

    class Done:
        def __init__(self, rc):
            self.returncode = rc

    def fake_run(cmd, *a, **k):
        calls.append(cmd)
        return Done(1 if cmd[:3] == ["docker", "image", "inspect"] else 0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    rc = cli.main(["run", "--vllm", str(cli.REPO / "configs/examples/qwen2.5-coder-1.5b-instruct.toml"),
                   "--out", str(tmp_path / "r")])
    assert rc == 1
    assert "rcb setup --vllm-image vllm/vllm-openai:v0.34.0" in capsys.readouterr().err
    assert all(c[:3] == ["docker", "image", "inspect"] for c in calls)  # nothing pulled or started
