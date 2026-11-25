"""Runs inside the kit-managed vLLM container (no network): serve, benchmark, stop.

The host writes launch.json and problems_<lang>.json into the run directory first.
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .client import RequestSettings, run_or_explain
from .problems import read_problems
from .server_info import context_warning, probe
from .vllm_launch import RUN_IN_CONTAINER

BASE = "http://localhost:8000"


def wait_healthy(proc: subprocess.Popen, log: Path, timeout_s: int = 1800) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"{BASE}/health", timeout=5)
            return
        except OSError:
            time.sleep(5)
    tail = "\n".join(log.read_text(errors="replace").splitlines()[-30:])
    raise RuntimeError(f"vLLM did not become ready; last lines of server.log:\n{tail}")


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()


def give_back(run: Path) -> None:
    """Files written as root in the container are handed to the host user who started the run."""
    uid, gid = os.environ.get("RCB_UID"), os.environ.get("RCB_GID")
    if uid is None or gid is None:
        return
    for p in [run, *run.rglob("*")]:
        try:
            os.chown(p, int(uid), int(gid), follow_symlinks=False)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    run = Path(RUN_IN_CONTAINER)
    launch = json.loads((run / "launch.json").read_text())
    settings = RequestSettings(**launch["request"])
    log = run / "server.log"
    print("starting: " + launch["command"], flush=True)
    with open(log, "a") as logf:
        proc = subprocess.Popen(launch["argv"], stdout=logf, stderr=subprocess.STDOUT)
    try:
        wait_healthy(proc, log)
        print("server ready", flush=True)
        info = asyncio.run(probe(f"{BASE}/v1", "bench"))
        (run / "server_info.json").write_text(json.dumps(info, indent=1))
        warning = context_warning(info, settings.max_tokens)
        if warning:
            print(f"rcb: warning: {warning}", file=sys.stderr, flush=True)
        problems = {l: read_problems(run / f"problems_{l}.json") for l in launch["languages"]}
        return run_or_explain(f"{BASE}/v1", "bench", launch["languages"], problems, run, settings)
    finally:
        stop(proc)
        give_back(run)


if __name__ == "__main__":
    sys.exit(main())
