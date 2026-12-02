"""Reports: a comparison table across runs, and the "how these scores were produced" section."""
from __future__ import annotations

import json
import shlex
from pathlib import Path

from .problems import LANGS, message

ORDER = ["py", "cpp", "go"]


def _load(run_dir: Path) -> tuple[dict, dict, dict]:
    d = Path(run_dir)
    run = json.loads((d / "run.json").read_text())
    scores = json.loads((d / "scores.json").read_text()) if (d / "scores.json").exists() else {}
    stats = {l: json.loads((d / f"stats_{l}.json").read_text()) for l in ORDER if (d / f"stats_{l}.json").exists()}
    return run, scores, stats


def _clock(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{round(seconds / 60)} min"


def _totals(stats: dict) -> tuple[int, int, int]:
    tokens = sum(s["completion_tokens"] for s in stats.values())
    samples = sum(s["samples"] for s in stats.values())
    return tokens, samples, sum(s["finish_length"] for s in stats.values())


def _empty(stats: dict) -> int | None:
    """Answers with no text (e.g. all reasoning); None for runs that didn't record it."""
    if not stats or any("empty_content" not in s for s in stats.values()):
        return None
    return sum(s["empty_content"] for s in stats.values())


def table(run_dirs: list[Path]) -> str:
    head = "| Run | Python | C++ | Go | Tokens/answer | Limit hits | Empty | Complete / continuation | Wall clock |"
    lines = [head, "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    pct = []
    for d in run_dirs:
        run, scores, stats = _load(d)
        p = {l: round(scores[l]["pass@1"] * 100, 1) for l in ORDER if l in scores}
        pct.append(p)
        tokens, samples, hits = _totals(stats)
        comp = sum(s.get("complete", 0) for s in scores.values())
        cont = sum(s.get("continuation", 0) for s in scores.values())
        wall = max((s["elapsed_s"] for s in stats.values()), default=0)  # languages run concurrently
        cells = [f"{p[l]:.1f}%" if l in p else "–" for l in ORDER]
        lines.append(f"| {run.get('label') or Path(d).name} | " + " | ".join(cells)
                     + f" | {round(tokens / max(samples, 1)):,} | {hits} | {'–' if (e := _empty(stats)) is None else e} | {comp} / {cont} | "
                     f"{_clock(wall)} |")
    if len(run_dirs) == 2:
        a, b = pct
        cells = [f"{b[l] - a[l]:+.1f}" if l in a and l in b else "–" for l in ORDER]
        lines.append("| Δ (points) | " + " | ".join(cells) + " |  |  |  |  |  |")
    return "\n".join(lines)


def _sampling(req: dict) -> str:
    sent = [f"{k} {req[k]}" for k in ("temperature",) if req.get(k) is not None]
    extra = req.get("extra_body") or {}
    sent += [f"`{k}`: `{json.dumps(v)}`" for k, v in extra.items()]
    if req.get("temperature") is None:
        return "the server's defaults for this model" + (f", plus {', '.join(sent)}" if sent else "")
    return ", ".join(sent)


def _command_block(launch: dict) -> str:
    argv = [launch.get("model_arg", "MODEL")]
    if launch.get("revision") and argv[0] != "/model":  # a local model has no revision
        argv += ["--revision", launch["revision"]]
    argv += launch.get("serve_args", [])
    parts, i, out = argv[1:], 0, []
    while i < len(parts):
        if i + 1 < len(parts) and not parts[i + 1].startswith("--"):
            out.append(f"{parts[i]} {shlex.quote(parts[i + 1])}")
            i += 2
        else:
            out.append(parts[i])
            i += 1
    return "vllm serve " + shlex.quote(argv[0]) + "".join(" \\\n  " + o for o in out)


def method(run_dir: Path) -> str:
    run, scores, stats = _load(run_dir)
    req, info = run.get("request", {}), run.get("server_info") or {}
    kind = {"vllm": "vLLM", "llamacpp": "llama.cpp server", "ollama": "Ollama"}.get(info.get("kind"),
                                                                                  "an OpenAI-compatible server")
    server = f"{kind} {info['version']}" if info.get("version") else kind
    lines = ["## How these scores were produced", ""]
    if run.get("mode") == "vllm" and run.get("launch"):
        launch = run["launch"]
        lines += [f"- **Server:** {server} (`{launch.get('image')}`), launched with the model's options:", "",
                  "  ```bash", "  " + _command_block(launch).replace("\n", "\n  "), "  ```"]
        if launch.get("host_args"):
            lines.append(f"  Machine tuning (memory and loading only; does not change outputs): "
                         f"`{shlex.join(launch['host_args'])}`.")
    else:
        lines.append(f"- **Server:** {server}, at the user's own launch settings.")
    tokens, samples, hits = _totals(stats)
    lines.append(f"- **Requests:** `/v1/chat/completions`, one user message, sampling with {_sampling(req)}, "
                 f"up to {req.get('max_tokens', 0):,} new tokens, {req.get('n', 1)} answer{'' if req.get('n', 1) == 1 else 's'} per problem. "
                 f"Answers averaged {round(tokens / max(samples, 1)):,} tokens including any reasoning; "
                 f"{hits} of {samples} reached the limit"
                 + (f" and {empty} were empty." if (empty := _empty(stats)) is not None else "."))
    example = message("py", "<signature and docstring>").split("\n\n")[0]
    lines.append(f"- **Prompt:** each problem's signature and docstring, with the request: *\"{example}\"*")
    lines.append("- **Scoring:** the code in the answer is used as written, including its imports and helper "
                 "functions. The problem's file header is added, and any `main()` or test functions the model "
                 "wrote are removed so they don't clash with the tests. An answer that gives only the "
                 "function body is placed under the problem's signature. Programs are run against the "
                 "tests by [MultiPL-E](https://github.com/nuprl/MultiPL-E)'s evaluators in a "
                 "network-isolated container; pass@1 with one answer per problem.")
    ds = run.get("datasets", {})
    names = []
    for l in ORDER:
        if l in ds:
            d = ds[l]
            src = f"{d['repo']}" + (f" `{d['config']}`" if d.get("config") else "")
            names.append(f"{LANGS[l].display}: {src} @ `{d['revision'][:7]}`")
    if names:
        lines.append("- **Problems:** " + "; ".join(names) + ". Python uses OpenAI's HumanEval; "
                     "C++ and Go use MultiPL-E's translations of it.")
    if run.get("hardware_note"):
        lines.append(f"- **Hardware:** {run['hardware_note']}")
    return "\n".join(lines) + "\n"
