"""rcb: realistic coding scores for models served through an OpenAI-compatible chat API."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, sandbox
from .client import RequestSettings, run_or_explain
from .problems import LANGS, load_problems, save_problems
from .report import method, table
from .scoring import SCORER_IMAGE, score_run
from .server_info import context_warning, normalize_endpoint, probe

REPO = Path(__file__).resolve().parent.parent
# Request fields that change answers; a run directory keeps one value for each
COMPARED = ("max_tokens", "temperature", "n", "extra_body")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rcb", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("setup", help="build the scorer image (and the vLLM runner image)")
    s.add_argument("--vllm-image", help="also build the runner image on this vLLM image, e.g. vllm/vllm-openai:v0.34.0")

    r = sub.add_parser("run", help="ask a model every problem, then score the answers")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--endpoint", help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1")
    src.add_argument("--vllm", type=Path, metavar="CONFIG.toml", help="start vLLM from this config")
    r.add_argument("--model", help="model name the endpoint serves (endpoint mode)")
    r.add_argument("--out", type=Path, required=True, help="run directory (created; reused to resume)")
    r.add_argument("--label", help="name shown in reports (default: the run directory's name)")
    r.add_argument("--languages", help="comma-separated: py,cpp,go (default: all)")
    r.add_argument("--max-tokens", type=int, help="answer budget; 32768 for thinking models, 4096 otherwise")
    r.add_argument("--temperature", type=float, help="unset = the server's default for the model")
    r.add_argument("--extra-body", type=json.loads, help="JSON merged into each request")
    r.add_argument("--concurrency", type=int, help="requests in flight (default 16)")
    r.add_argument("--limit", type=int, help="only the first N problems per language")
    r.add_argument("--n", type=int, help="answers per problem (default 1)")
    r.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"), help="default: $OPENAI_API_KEY")
    r.add_argument("--deadline-hours", type=float, help="stop after this long (answers so far are kept)")
    r.add_argument("--no-score", action="store_true", help="only collect answers")
    r.add_argument("--hf-cache", type=Path, help="Hugging Face home for managed vLLM "
                   "(default: $HF_HOME, else ~/.cache/huggingface)")
    r.add_argument("--hardware-note", help="free text shown in the method section")

    sc = sub.add_parser("score", help="score (or re-score) a run directory")
    sc.add_argument("run_dir", type=Path)
    sc.add_argument("--workers", type=int)

    rp = sub.add_parser("report", help="comparison table, or the method section with --method")
    rp.add_argument("run_dirs", type=Path, nargs="+")
    rp.add_argument("--method", action="store_true")
    return p


def _mismatch(old: dict, new: dict) -> str | None:
    pairs = [("model", old.get("model"), new.get("model")),
             ("endpoint", old.get("endpoint"), new.get("endpoint")),
             ("launch", (old.get("launch") or {}).get("argv"), (new.get("launch") or {}).get("argv")),
             ("image", (old.get("launch") or {}).get("image"), (new.get("launch") or {}).get("image"))]
    pairs += [(k, old.get("request", {}).get(k), new["request"].get(k)) for k in COMPARED]
    old_ds, new_ds = old.get("datasets") or {}, new.get("datasets") or {}
    pairs += [(f"dataset {lang} revision", old_ds[lang].get("revision"), new_ds[lang].get("revision"))
              for lang in old_ds if lang in new_ds]
    # a larger --limit extends a run; a smaller one (or a limit on a full run) would drop answers
    a, b = old.get("limit"), new.get("limit")
    if b is not None and (a is None or b < a):
        pairs.append(("limit", a, b))
    for name, a, b in pairs:
        if a != b:
            return f"{name}: {a} → {b}"
    return None


def _cmd_run(args, parser) -> int:
    langs = args.languages.split(",") if args.languages else list(LANGS)
    bad = [l for l in langs if l not in LANGS]
    if bad:
        parser.error(f"unknown language(s): {', '.join(bad)}; choose from {', '.join(LANGS)}")
    run_dir: Path = args.out
    if args.vllm:
        from .vllm_launch import launch_record, load_config, runner_image
        try:
            cfg = load_config(args.vllm)
        except ValueError as e:
            parser.error(str(e))
        if subprocess.run(["docker", "image", "inspect", runner_image(cfg)],
                          capture_output=True).returncode != 0:
            print(f"rcb: runner image for {cfg.image} not found; run "
                  f"`rcb setup --vllm-image {cfg.image}` first", file=sys.stderr)
            return 1
        s = cfg.request
        langs = args.languages.split(",") if args.languages else cfg.languages
        record = {"mode": "vllm", "model": cfg.model, "endpoint": None, "launch": launch_record(cfg)}
    else:
        if not args.model:
            parser.error("--model is required with --endpoint")
        if not args.max_tokens:
            parser.error("--max-tokens is required with --endpoint (32768 for thinking models, 4096 otherwise)")
        s = RequestSettings(max_tokens=args.max_tokens)
        record = {"mode": "endpoint", "model": args.model, "endpoint": normalize_endpoint(args.endpoint),
                  "launch": None}
    if not args.no_score:
        sandbox.require_image(SCORER_IMAGE)  # fail now, not after hours of generation
    for k in ("max_tokens", "temperature", "n", "extra_body", "concurrency"):
        if getattr(args, k, None) is not None:
            setattr(s, k, getattr(args, k))
    s.api_key = args.api_key if not args.vllm else None
    s.deadline_s = args.deadline_hours * 3600 if args.deadline_hours else None

    run = {"rcb_version": __version__, "label": args.label or run_dir.name, **record,
           "request": s.to_json(), "languages": langs, "limit": args.limit,
           "datasets": {l: {"repo": LANGS[l].repo, "config": LANGS[l].config, "revision": LANGS[l].revision}
                        for l in langs},
           "hardware_note": args.hardware_note}
    run_json = run_dir / "run.json"
    if run_json.exists():
        old = json.loads(run_json.read_text())
        diff = _mismatch(old, run)
        if diff:
            print(f"rcb: run dir {run_dir} was started with different settings: {diff}; use a new --out",
                  file=sys.stderr)
            return 2
        run["started"] = old.get("started")
    run_dir.mkdir(parents=True, exist_ok=True)
    run.setdefault("started", None)
    run["started"] = run["started"] or _now()

    problems = {}
    for l in langs:
        problems[l] = load_problems(l)[: args.limit] if args.limit else load_problems(l)
        save_problems(run_dir / f"problems_{l}.json", l, problems[l])

    if args.vllm:
        from .vllm_launch import default_hf_home, download_command, prepare_hf_cache, serve_command
        hf_cache = prepare_hf_cache(args.hf_cache or default_hf_home())
        run_json.write_text(json.dumps(run, indent=1))
        (run_dir / "launch.json").write_text(json.dumps(
            {**run["launch"], "request": s.to_json(), "languages": langs}, indent=1))
        dl = download_command(cfg, hf_cache)
        if dl:
            subprocess.run(dl, check=True)
        rc = subprocess.run(serve_command(cfg, run_dir.resolve(), hf_cache)).returncode
        info_path = run_dir / "server_info.json"
        run["server_info"] = json.loads(info_path.read_text()) if info_path.exists() else None
        if rc != 0:
            run_json.write_text(json.dumps(run, indent=1))
            print(f"rcb: the vLLM container exited with {rc}; see the messages above and "
                  f"{run_dir / 'server.log'}", file=sys.stderr)
            return 1
    else:
        info = asyncio.run(probe(run["endpoint"], args.model, s.api_key))
        run["server_info"] = info
        warning = context_warning(info, s.max_tokens)
        if warning:
            print(f"rcb: warning: {warning}", file=sys.stderr)
        run_json.write_text(json.dumps(run, indent=1))
        if run_or_explain(run["endpoint"], args.model, langs, problems, run_dir, s):
            return 1
    run["finished"] = _now()
    run_json.write_text(json.dumps(run, indent=1))
    if not args.no_score:
        score_run(run_dir)
        print(table([run_dir]))
    return 0


def _cmd_setup(args) -> int:
    if not (REPO / "docker" / "scorer" / "Dockerfile").exists():
        print("rcb: setup builds images from a source checkout; clone the repository and "
              "`pip install -e .` there", file=sys.stderr)
        return 1
    subprocess.run(["docker", "build", "-f", "docker/scorer/Dockerfile", "-t", SCORER_IMAGE, "."],
                   cwd=REPO, check=True)
    if args.vllm_image:
        from .vllm_launch import VllmConfig, runner_image
        tag = runner_image(VllmConfig("", None, None, args.vllm_image, [], [], RequestSettings(1)))
        subprocess.run(["docker", "build", "-f", "docker/vllm/Dockerfile", "--build-arg",
                        f"VLLM_IMAGE={args.vllm_image}", "-t", tag, "."], cwd=REPO, check=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return _dispatch(args, parser)
    except FileNotFoundError as e:
        if e.filename != "docker":
            raise
        print("rcb: docker not found; install Docker and make sure `docker` is on PATH", file=sys.stderr)
    except subprocess.CalledProcessError as e:
        print(f"rcb: `{' '.join(map(str, e.cmd[:2]))} ...` failed with exit code {e.returncode}; "
              f"see the messages above", file=sys.stderr)
    except RuntimeError as e:
        print(f"rcb: {e}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\nrcb: interrupted; answers so far are saved; rerun the same command to resume",
              file=sys.stderr)
        return 130
    return 1


def _dispatch(args, parser) -> int:
    if args.cmd == "setup":
        return _cmd_setup(args)
    if args.cmd == "run":
        return _cmd_run(args, parser)
    if args.cmd == "score":
        _require_run_dirs([args.run_dir])
        score_run(args.run_dir, workers=args.workers)
        print(table([args.run_dir]))
        return 0
    if args.cmd == "report":
        _require_run_dirs(args.run_dirs)
        for d in args.run_dirs:
            if not (d / "scores.json").exists():
                print(f"rcb: note: {d} has no scores yet; run `rcb score {d}`", file=sys.stderr)
        print(method(args.run_dirs[0]) if args.method else table(args.run_dirs))
        return 0
    return 2


def _require_run_dirs(dirs: list[Path]) -> None:
    for d in dirs:
        if not (d / "run.json").is_file():
            raise RuntimeError(f"{d} is not a run directory (no run.json); `rcb run --out` creates one")


if __name__ == "__main__":
    sys.exit(main())
