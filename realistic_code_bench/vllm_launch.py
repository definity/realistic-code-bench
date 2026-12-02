"""Managed vLLM: serve a model and run the benchmark client in one network-less container.

The config separates the model's recipe (`serve_args`, published with the scores) from machine
tuning that doesn't change outputs (`host_args`, recorded separately).
"""
from __future__ import annotations

import hashlib
import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .client import RequestSettings
from .problems import LANGS

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

HF_IN_CONTAINER = "/hf"  # the host's HF_HOME, mounted here (HF_HOME=/hf)
RUN_IN_CONTAINER = "/rcb-run"


@dataclass
class VllmConfig:
    model: str
    model_path: Path | None
    revision: str | None
    image: str
    serve_args: list[str]
    host_args: list[str]
    request: RequestSettings
    languages: list[str] = field(default_factory=lambda: ["py", "cpp", "go"])


def load_config(path: Path) -> VllmConfig:
    data = tomllib.loads(Path(path).read_text())
    m, v, r = data.get("model", {}), data.get("vllm", {}), data.get("request", {})
    if ("id" in m) == ("path" in m):
        raise ValueError(f"{path}: [model] needs exactly one of `id` (Hugging Face) or `path` (local)")
    if "image" not in v:
        raise ValueError(f"{path}: [vllm] needs `image`, e.g. \"vllm/vllm-openai:v0.34.0\"")
    if "max_tokens" not in r:
        raise ValueError(f"{path}: [request] needs `max_tokens`")
    languages = list(r.get("languages", ["py", "cpp", "go"]))
    unknown = [lang for lang in languages if lang not in LANGS]
    if unknown:
        raise ValueError(f"{path}: unknown language(s): {', '.join(unknown)}; choose from {', '.join(LANGS)}")
    local = Path(m["path"]) if "path" in m else None
    return VllmConfig(
        model=m.get("id") or str(local),
        model_path=local,
        revision=m.get("revision"),
        image=v["image"],
        serve_args=list(v.get("serve_args", [])),
        host_args=list(v.get("host_args", [])),
        request=RequestSettings(max_tokens=r["max_tokens"], temperature=r.get("temperature"),
                                n=r.get("n", 1), extra_body=r.get("extra_body"),
                                concurrency=r.get("concurrency", 16)),
        languages=languages,
    )


def runner_image(cfg: VllmConfig) -> str:
    """Name the runner image after its base: the base's tag for readability, plus a short hash of
    the full base reference so two bases with the same tag (e.g. two `:latest`) don't share a name."""
    tag = cfg.image.rsplit(":", 1)[1] if ":" in cfg.image.rsplit("/", 1)[-1] else "latest"
    base = hashlib.sha256(cfg.image.encode()).hexdigest()[:8]
    return f"realistic-code-bench-vllm:{tag[:64]}-{base}-{__version__}"


def model_arg(cfg: VllmConfig) -> str:
    return "/model" if cfg.model_path else cfg.model


def vllm_argv(cfg: VllmConfig) -> list[str]:
    argv = ["vllm", "serve", model_arg(cfg), "--served-model-name", "bench", "--port", "8000"]
    if cfg.revision and not cfg.model_path:
        argv += ["--revision", cfg.revision]
    return argv + cfg.serve_args + cfg.host_args


def launch_record(cfg: VllmConfig) -> dict:
    """What goes into launch.json (read inside the container) and run.json."""
    return {"image": cfg.image, "runner_image": runner_image(cfg), "model": cfg.model,
            "model_arg": model_arg(cfg), "revision": cfg.revision,
            "serve_args": cfg.serve_args, "host_args": cfg.host_args,
            "argv": vllm_argv(cfg), "command": shlex.join(vllm_argv(cfg))}


def default_hf_home() -> Path:
    """The host's Hugging Face home: $HF_HOME, else ~/.cache/huggingface."""
    env = os.environ.get("HF_HOME")
    return Path(env) if env else Path.home() / ".cache" / "huggingface"


def prepare_hf_cache(hf_cache: Path) -> Path:
    """Create the cache as the current user; `docker -v` would create a missing one owned by root."""
    hf_cache = Path(hf_cache).expanduser().resolve()
    hf_cache.mkdir(parents=True, exist_ok=True)
    return hf_cache


def download_command(cfg: VllmConfig, hf_cache: Path) -> list[str] | None:
    """Fetch the weights into the Hugging Face cache (network, no GPU). None for a local model.

    Runs as the host user, so everything it adds to the cache stays owned by that user."""
    if cfg.model_path:
        return None
    cmd = ["docker", "run", "--rm", "--pull", "never", "--user", f"{os.getuid()}:{os.getgid()}",
           "--entrypoint", "hf", "-e", "HF_TOKEN", "-e", "HOME=/tmp", "-e", f"HF_HOME={HF_IN_CONTAINER}",
           "-v", f"{hf_cache}:{HF_IN_CONTAINER}", runner_image(cfg)]
    rev = ["--revision", cfg.revision] if cfg.revision else []
    return cmd + ["download", cfg.model] + rev


def serve_command(cfg: VllmConfig, run_dir: Path, hf_cache: Path) -> list[str]:
    cmd = ["docker", "run", "--rm", "--pull", "never", "--gpus", "all", "--network", "none", "--ipc", "host",
           "-v", f"{run_dir}:{RUN_IN_CONTAINER}",
           "-v", f"{hf_cache}:{HF_IN_CONTAINER}:ro",
           "-e", f"HF_HOME={HF_IN_CONTAINER}", "-e", "HF_HUB_OFFLINE=1",
           # files written in the container are handed back to this user (see inner.give_back)
           "-e", f"RCB_UID={os.getuid()}", "-e", f"RCB_GID={os.getgid()}"]
    if cfg.model_path:
        cmd += ["-v", f"{cfg.model_path}:/model:ro"]
    return cmd + [runner_image(cfg), "python3", "-m", "realistic_code_bench.inner"]
