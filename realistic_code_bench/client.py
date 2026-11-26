"""Send the problems to an OpenAI-compatible chat endpoint and save every answer.

Sampling settings the user did not give are not sent, so the server applies the model's own
defaults, as it would for anyone using the model. Each finished answer is appended to a
checkpoint file at once, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import aiohttp

from .problems import Problem, message


# Waits before each retry of a request that failed for a reason that may pass: a 5xx, a 429, or
# a dropped connection. A 4xx other than 429 won't change on retry, so it fails at once.
RETRY_DELAYS = (10, 60, 300)


class RequestFailed(RuntimeError):
    pass


class DeadlineReached(RuntimeError):
    pass


@dataclass
class RequestSettings:
    max_tokens: int
    temperature: float | None = None
    n: int = 1
    extra_body: dict | None = None
    concurrency: int = 16
    deadline_s: float | None = None
    api_key: str | None = None

    def to_json(self) -> dict:
        """Settings worth recording (never the API key)."""
        d = asdict(self)
        d.pop("api_key")
        return d


def load_checkpoint(path: Path) -> tuple[dict[str, dict], int]:
    """(records by problem name, elapsed seconds before this resume). Skips torn lines."""
    records, elapsed = {}, 0
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.replace("\x00", "").strip()  # NUL bytes appear after a power loss
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                elapsed = max(elapsed, r.pop("elapsed_total", 0))
                records[r["name"]] = r
    except FileNotFoundError:
        pass
    return records, elapsed


def _body(model: str, lang: str, p: Problem, s: RequestSettings) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": message(lang, p.prompt)}],
            "n": s.n, "max_tokens": s.max_tokens}
    if s.temperature is not None:
        body["temperature"] = s.temperature
    body.update(s.extra_body or {})
    return body


def _record(name: str, data: dict) -> dict:
    return {
        "name": name,
        "completions": [
            {"content": c.get("message", {}).get("content") or "",
             "reasoning_chars": len(c.get("message", {}).get("reasoning_content")
                                    or c.get("message", {}).get("reasoning") or ""),
             "finish_reason": c.get("finish_reason")}
            for c in data["choices"]
        ],
        "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
    }


async def run_language(base_url: str, model: str, lang: str, problems: list[Problem], run_dir: Path,
                       s: RequestSettings, session: aiohttp.ClientSession,
                       sem: asyncio.Semaphore | None = None) -> dict:
    run_dir = Path(run_dir)
    ckpt_path = run_dir / f"answers_{lang}.partial.jsonl"
    prior, base_elapsed = load_checkpoint(ckpt_path)
    final, stats_path = run_dir / f"answers_{lang}.jsonl", run_dir / f"stats_{lang}.json"
    if final.exists():  # a finished run being extended (e.g. a larger --limit): keep its answers
        earlier, _ = load_checkpoint(final)
        prior = {**earlier, **prior}
        if stats_path.exists():
            base_elapsed = max(base_elapsed, json.loads(stats_path.read_text()).get("elapsed_s", 0))
    todo = [p for p in problems if p.name not in prior]
    if prior:
        print(f"[{lang}] resuming: {len(prior)} done, {len(todo)} to go", flush=True)
    sem = sem or asyncio.Semaphore(s.concurrency)
    headers = {"Authorization": f"Bearer {s.api_key}"} if s.api_key else {}
    t0, done = time.time(), dict(prior)

    async def post(p: Problem) -> dict:
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                async with session.post(f"{base_url}/chat/completions", json=_body(model, lang, p, s),
                                        headers=headers) as resp:
                    text = await resp.text()
                    status = resp.status
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    data = {}
                if status < 300 and "choices" in data:
                    return data
                error = f"HTTP {status}: {text[:500]}"
                retryable = status >= 500 or status == 429
            except aiohttp.ClientError as e:
                error, retryable = f"connection error: {e!r}", True
            if not retryable or attempt == len(RETRY_DELAYS):
                raise RequestFailed(f"{lang} {p.name}: {error}")
            print(f"[{lang}] {p.name}: {error[:200]}; retrying in {RETRY_DELAYS[attempt]}s", flush=True)
            await asyncio.sleep(RETRY_DELAYS[attempt])

    async def one(p: Problem, ckpt) -> None:
        async with sem:
            data = await post(p)
        rec = _record(p.name, data)
        done[p.name] = rec
        ckpt.write(json.dumps({**rec, "elapsed_total": round(base_elapsed + time.time() - t0)}) + "\n")
        ckpt.flush()
        if len(done) % 20 == 0:
            print(f"[{lang}] {len(done)}/{len(problems)} done, {time.time() - t0:.0f}s", flush=True)

    with open(ckpt_path, "a", encoding="utf-8") as ckpt:
        tasks = [asyncio.ensure_future(one(p, ckpt)) for p in todo]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    results = [done[p.name] for p in problems]
    comps = [c for r in results for c in r["completions"]]
    tokens = sum(r["completion_tokens"] or 0 for r in results)
    stats = {
        "problems": len(results),
        "samples": len(comps),
        "elapsed_s": round(base_elapsed + time.time() - t0),
        "completion_tokens": tokens,
        "tokens_per_sample": round(tokens / max(len(comps), 1)),
        "finish_length": sum(c["finish_reason"] == "length" for c in comps),
        "empty_content": sum(not c["content"].strip() for c in comps),
    }
    with open(final, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in results)
    stats_path.write_text(json.dumps(stats, indent=1))
    os.remove(ckpt_path)
    return stats


async def run_languages(base_url: str, model: str, langs: list[str], problems: dict[str, list[Problem]],
                        run_dir: Path, s: RequestSettings) -> dict[str, dict]:
    """All languages at once over one shared concurrency limit: with thinking models each
    language ends in a long tail of slow answers, and running them together keeps the batch full."""
    sem = asyncio.Semaphore(s.concurrency)
    # No read timeout: a non-streamed answer arrives all at once, and long thinking can take hours
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [asyncio.ensure_future(run_language(base_url, model, l, problems[l], run_dir, s, session, sem))
                 for l in langs]
        try:
            stats = await asyncio.wait_for(asyncio.gather(*tasks), timeout=s.deadline_s)
        except BaseException as e:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if isinstance(e, asyncio.TimeoutError):  # only wait_for raises it here
                raise DeadlineReached(f"stopped at the --deadline-hours limit "
                                      f"({s.deadline_s / 3600:g} h)") from None
            raise
    return dict(zip(langs, stats))


def run_or_explain(base_url: str, model: str, langs: list[str], problems: dict[str, list[Problem]],
                   run_dir: Path, s: RequestSettings) -> int:
    """run_languages; a request that still fails after retries ends with how to resume (exit 1)."""
    import sys
    try:
        asyncio.run(run_languages(base_url, model, langs, problems, run_dir, s))
        return 0
    except (RequestFailed, DeadlineReached) as e:
        print(f"rcb: {e}\nrcb: answers so far are saved; rerun the same command to resume", file=sys.stderr)
        return 1
