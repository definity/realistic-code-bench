"""Score a run: build programs from the answers, run MultiPL-E's evaluator, compute pass@k."""
from __future__ import annotations

import gzip
import json
import os
import tempfile
from math import comb
from pathlib import Path

from . import __version__
from .problems import LANGS, Problem, read_problems
from .programs import build_program
from .sandbox import run_evaluator

SCORER_IMAGE = f"realistic-code-bench-scorer:{__version__}"


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k from n samples with c correct."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def write_inputs(lang: str, problems: list[Problem], programs: list[dict], in_dir: Path) -> None:
    by_name = {e["name"]: e for e in programs}
    for p in problems:
        if p.name not in by_name:
            continue
        doc = {"name": p.name, "language": LANGS[lang].evaluator, "prompt": "",
               "completions": by_name[p.name]["programs"], "tests": p.tests, "stop_tokens": p.stop_tokens}
        with gzip.open(Path(in_dir) / f"{p.name}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(doc, f)


def collect(results_dir: Path) -> dict[str, list[str]]:
    out = {}
    for path in Path(results_dir).glob("*.results.json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        out[d["name"]] = [r["status"] for r in d["results"]]
    return out


def aggregate(programs: list[dict], results: dict[str, list[str]], k: int = 1) -> dict:
    """Score over every answered problem; a problem without results counts as failed."""
    scores, passed, modes = [], 0, {"complete": 0, "continuation": 0}
    for e in programs:
        statuses = results.get(e["name"], [])
        n, c = len(e["programs"]), sum(s == "OK" for s in statuses)
        scores.append(pass_at_k(n, c, k) if n >= k else 0.0)
        passed += c > 0
        for m in e["modes"]:
            modes[m] += 1
    return {f"pass@{k}": sum(scores) / max(len(scores), 1), "problems": len(programs), "passed": passed, **modes}


def build_programs(lang: str, problems: list[Problem], answers: list[dict]) -> list[dict]:
    by_name = {p.name: p for p in problems}
    out = []
    for a in answers:
        built = [build_program(by_name[a["name"]], lang, c["content"]) for c in a["completions"]]
        out.append({"name": a["name"], "programs": [b[0] for b in built], "modes": [b[1] for b in built]})
    return out


def score_run(run_dir: Path, image: str = SCORER_IMAGE, workers: int | None = None) -> dict:
    run_dir = Path(run_dir)
    workers = workers or os.cpu_count() or 1
    scores = {}
    for lang in LANGS:
        answers_path = run_dir / f"answers_{lang}.jsonl"
        if not answers_path.exists():
            continue
        problems = read_problems(run_dir / f"problems_{lang}.json")
        answers = [json.loads(l) for l in answers_path.read_text().splitlines() if l.strip()]
        programs = build_programs(lang, problems, answers)
        (run_dir / f"programs_{lang}.json").write_text(json.dumps(programs, indent=1))
        with tempfile.TemporaryDirectory(prefix="rcb-in-") as in_dir, \
                tempfile.TemporaryDirectory(prefix="rcb-out-") as out_dir:
            os.chmod(in_dir, 0o755)
            write_inputs(lang, problems, programs, Path(in_dir))
            run_evaluator(Path(in_dir), Path(out_dir), image, workers)
            results = collect(Path(out_dir))
        (run_dir / f"results_{lang}.json").write_text(
            json.dumps({e["name"]: results.get(e["name"], []) for e in programs}, indent=1))
        scores[lang] = aggregate(programs, results)
        print(f"[{lang}] pass@1 {scores[lang]['pass@1'] * 100:.1f}% "
              f"({scores[lang]['passed']}/{scores[lang]['problems']})", flush=True)
    (run_dir / "scores.json").write_text(json.dumps(scores, indent=1))
    return scores
