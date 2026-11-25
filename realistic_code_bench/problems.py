"""Benchmark problems: HumanEval for Python, MultiPL-E's translations for the other languages.

Each dataset is pinned to a revision and downloaded once as parquet into a local cache.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Lang:
    key: str
    display: str
    fence: str
    repo: str
    config: str
    revision: str
    evaluator: str  # language key MultiPL-E's evaluator dispatches on
    count: int


MULTIPL_E = ("nuprl/MultiPL-E", "28441b6024e71d4a1c1c0f6bf171c935cd5a43f2")
HUMANEVAL = ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544")

LANGS: dict[str, Lang] = {
    "py": Lang("py", "Python", "python", HUMANEVAL[0], "openai_humaneval", HUMANEVAL[1], "py", 164),
    "cpp": Lang("cpp", "C++", "cpp", MULTIPL_E[0], "humaneval-cpp", MULTIPL_E[1], "cpp", 161),
    "go": Lang("go", "Go", "go", MULTIPL_E[0], "humaneval-go", MULTIPL_E[1], "go_test.go", 154),
}

# Stop words for continuing a Python prompt (the BigCode harness's HumanEval list)
PY_STOP = ["\nclass", "\ndef", "\n#", "\n@", "\nprint", "\nif", "\n```", "<file_sep>"]


@dataclass(frozen=True)
class Problem:
    name: str
    prompt: str
    tests: str
    stop_tokens: list[str]


def message(lang: str, prompt: str) -> str:
    """The single user turn sent to the model."""
    lg = LANGS[lang]
    return (f"Complete the following {lg.display} function. Reply with the complete function "
            f"in a single code block, including any imports and helper functions it needs.\n\n"
            f"```{lg.fence}\n{prompt.strip()}\n```")


def rows_to_problems(lang: str, rows: list[dict]) -> list[Problem]:
    if lang == "py":
        out = []
        for row in rows:
            num = int(re.search(r"\d+", row["task_id"]).group(0))
            entry = row["entry_point"]
            out.append(Problem(f"HumanEval_{num}_{entry}", row["prompt"].strip(),
                               "\n" + row["test"] + "\n" + f"check({entry})", list(PY_STOP)))
        return out
    return [Problem(row["name"], row["prompt"].strip(), row["tests"],
                    list(row["stop_tokens"]) + ["<file_sep>"]) for row in rows]


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(url, timeout=120) as resp:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
        os.replace(tmp, dest)  # a killed download never leaves a truncated cache file
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def default_cache() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "realistic-code-bench"


def load_problems(lang: str, cache_dir: Path | None = None) -> list[Problem]:
    import pyarrow.parquet as pq

    lg = LANGS[lang]
    path = Path(cache_dir or default_cache()) / lg.repo / lg.revision / f"{lg.config}.parquet"
    if not path.exists():
        url = (f"https://huggingface.co/datasets/{lg.repo}/resolve/{lg.revision}/"
               f"{lg.config}/test-00000-of-00001.parquet")
        _download(url, path)
    return rows_to_problems(lang, pq.read_table(path).to_pylist())


def save_problems(path: Path, lang: str, problems: list[Problem]) -> None:
    """Freeze a run's problems (with the exact messages sent) into the run directory."""
    Path(path).write_text(json.dumps(
        [{**asdict(p), "message": message(lang, p.prompt)} for p in problems], indent=1))


def read_problems(path: Path) -> list[Problem]:
    return [Problem(d["name"], d["prompt"], d["tests"], d["stop_tokens"])
            for d in json.loads(Path(path).read_text())]
