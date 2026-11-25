"""Run MultiPL-E's evaluator over model-written programs in locked-down containers.

Generated code never runs on the host. Each problem is scored in its own container, so a
program can only affect its own problem's result. The container has no network, runs as an
unprivileged user with every capability dropped, a read-only root filesystem, and memory,
swap and process limits. Its only mount is that one problem's input, read-only, so nothing
it does can write to the host. The evaluator writes its result inside the container's
size-capped /tmp and prints it; the host reads at most MAX_RESULT_BYTES of it and accepts it
only if it names the right problem and covers exactly the programs that were submitted.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAX_RESULT_BYTES = 8 << 20
PROBLEM_TIMEOUT_S = 900  # per problem; MultiPL-E's own per-program timeout is much shorter

# Runs inside the container: evaluate one problem, then print its (size-capped) result file
SCRIPT = ('python3 main.py --file "/in/$1" --output-dir /tmp/out --max-workers "$2" >&2 '
          f'&& head -c {MAX_RESULT_BYTES + 1} "/tmp/out/${{1%.json.gz}}.results.json.gz"')


def docker_args(image: str, problem_file: Path, container: str, workers: int) -> list[str]:
    return [
        "docker", "run", "--rm", "--pull", "never", "--name", container,
        "--network", "none",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--read-only",
        "--tmpfs", "/tmp:rw,exec,size=1g",  # C++ and Go run compiled binaries from /tmp
        "--memory", "2g", "--memory-swap", "2g",
        "--pids-limit", "256",
        "-e", "HOME=/tmp", "-e", "GOCACHE=/tmp/go-cache", "-e", "GOPATH=/tmp/go",
        "-e", "GOTOOLCHAIN=local",
        "-v", f"{problem_file}:/in/{problem_file.name}:ro",
        "--entrypoint", "sh",
        image,
        "-c", SCRIPT, "rcb", problem_file.name, str(workers),
    ]


def accept_result(blob: bytes, doc: dict) -> dict | None:
    """The evaluator's result for `doc` (the submitted input), or None if it isn't trustworthy."""
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(blob)) as f:
            raw = f.read(MAX_RESULT_BYTES + 1)
        if len(raw) > MAX_RESULT_BYTES:
            return None
        d = json.loads(raw)
        results = d["results"]
        if d["name"] != doc["name"] or len(results) != len(doc["completions"]):
            return None
        for r, c in zip(results, doc["completions"]):
            if r["program"] != doc["prompt"] + c + "\n" + doc["tests"] or not isinstance(r["status"], str):
                return None
        return d
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        return None


def require_image(image: str) -> None:
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
        raise RuntimeError(f"scorer image {image} not found; run `rcb setup` first")


def score_problem(problem_file: Path, image: str) -> dict | None:
    with gzip.open(problem_file, "rt", encoding="utf-8") as f:
        doc = json.load(f)
    container = f"rcb-score-{uuid.uuid4().hex[:12]}"
    try:
        proc = subprocess.run(docker_args(image, problem_file.resolve(), container, 1),
                              capture_output=True, timeout=PROBLEM_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", container], capture_output=True)
        print(f"rcb: {doc['name']}: scoring timed out; counted as failed", file=sys.stderr)
        return None
    result = accept_result(proc.stdout, doc) if proc.returncode == 0 else None
    if result is None:
        print(f"rcb: {doc['name']}: no valid result (container exit {proc.returncode}); counted as failed",
              file=sys.stderr)
    return result


def run_evaluator(in_dir: Path, dst: Path, image: str, workers: int) -> None:
    """Score every <name>.json.gz in in_dir, writing validated <name>.results.json.gz to dst."""
    require_image(image)
    Path(dst).mkdir(parents=True, exist_ok=True)
    files = sorted(Path(in_dir).glob("*.json.gz"))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for result in pool.map(lambda p: score_problem(p, image), files):
            if result is not None:
                with gzip.open(Path(dst) / f"{result['name']}.results.json.gz", "wt", encoding="utf-8") as f:
                    json.dump(result, f)
