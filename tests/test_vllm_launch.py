import os
import subprocess
from pathlib import Path

import pytest

from realistic_code_bench.vllm_launch import (
    VllmConfig, default_hf_home, download_command, launch_record, prepare_hf_cache, load_config, runner_image,
    serve_command,
)
from realistic_code_bench.client import RequestSettings

EX = Path(__file__).resolve().parent.parent / "configs" / "examples"


def test_load_non_thinking_example():
    cfg = load_config(EX / "qwen2.5-coder-1.5b-instruct.toml")
    assert cfg.model == "Qwen/Qwen2.5-Coder-1.5B-Instruct" and cfg.model_path is None
    assert cfg.request.temperature == 0.2 and cfg.request.max_tokens == 4096
    assert cfg.serve_args == ["--dtype", "bfloat16", "--max-model-len", "32768"]
    assert cfg.host_args == ["--gpu-memory-utilization", "0.85"]
    assert cfg.languages == ["py", "cpp", "go"]


def test_load_thinking_example_leaves_temperature_unset():
    cfg = load_config(EX / "deepseek-r1-distill-qwen-1.5b.toml")
    assert cfg.request.temperature is None and cfg.request.max_tokens == 32768
    assert "--reasoning-parser" in cfg.serve_args


def write(tmp_path, model_section):
    p = tmp_path / "c.toml"
    p.write_text(model_section + '\n[vllm]\nimage = "vllm/vllm-openai:v0.34.0"\nserve_args = []\n'
                 '[request]\nmax_tokens = 10\n')
    return p


def test_both_id_and_path_rejected(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        load_config(write(tmp_path, '[model]\nid = "a/b"\npath = "/x"'))


def test_neither_id_nor_path_rejected(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        load_config(write(tmp_path, "[model]"))


def test_defaults_when_optional_fields_missing(tmp_path):
    cfg = load_config(write(tmp_path, '[model]\nid = "a/b"'))
    assert cfg.host_args == [] and cfg.languages == ["py", "cpp", "go"] and cfg.request.concurrency == 16


def test_runner_image_tag():
    cfg = load_config(EX / "qwen2.5-coder-1.5b-instruct.toml")
    tag = runner_image(cfg)
    assert tag.startswith("realistic-code-bench-vllm:v0.34.0-") and tag.endswith("-0.1.0")


def _runner_for(image):
    return runner_image(VllmConfig("", None, None, image, [], [], RequestSettings(1)))


def test_runner_images_differ_for_bases_with_the_same_tag():
    assert _runner_for("vllm/vllm-openai:latest") != _runner_for("nvcr.io/nvidia/vllm:latest")
    assert _runner_for("vllm/vllm-openai") != _runner_for("example.com/vllm-openai")


def test_runner_image_is_stable_and_a_valid_docker_tag():
    import re
    for image in ["vllm/vllm-openai:v0.34.0", "localhost:5000/vllm", "vllm/vllm-openai@sha256:" + "a" * 64]:
        tag = _runner_for(image).split(":", 1)[1]
        assert _runner_for(image) == _runner_for(image)
        assert re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", tag), tag


def test_serve_command_hub_model(tmp_path):
    cfg = load_config(EX / "qwen2.5-coder-1.5b-instruct.toml")
    cmd = serve_command(cfg, tmp_path / "run", tmp_path / "hf")
    j = " ".join(cmd)
    assert "--network none" in j and "--gpus all" in j
    assert f"{tmp_path / 'hf'}:/hf:ro" in cmd and "HF_HOME=/hf" in cmd
    assert "HF_HUB_OFFLINE=1" in cmd and f"{tmp_path / 'run'}:/rcb-run" in cmd
    assert cmd[-3:] == ["python3", "-m", "realistic_code_bench.inner"]


def test_serve_command_local_model_mounted_read_only(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text(f'[model]\npath = "{tmp_path}/weights"\n[vllm]\nimage = "vllm/vllm-openai:v0.34.0"\n'
                 'serve_args = []\n[request]\nmax_tokens = 10\n')
    cfg = load_config(p)
    assert f"{tmp_path}/weights:/model:ro" in serve_command(cfg, tmp_path / "run", tmp_path / "hf")
    assert download_command(cfg, tmp_path / "hf") is None
    assert launch_record(cfg)["model_arg"] == "/model"


def test_download_command_hub_model(tmp_path):
    cfg = load_config(EX / "qwen2.5-coder-1.5b-instruct.toml")
    cmd = download_command(cfg, tmp_path / "hf")
    assert "--gpus" not in cmd and "--network" not in cmd
    assert f"{tmp_path / 'hf'}:/hf" in cmd and "HF_HOME=/hf" in cmd and "HOME=/tmp" in cmd
    # runs as the host user, so the files it adds to the user's cache stay theirs
    assert cmd[cmd.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    assert cmd[-2:] == ["download", "Qwen/Qwen2.5-Coder-1.5B-Instruct"]


def test_launch_record_separates_args():
    cfg = load_config(EX / "qwen2.5-coder-1.5b-instruct.toml")
    rec = launch_record(cfg)
    assert rec["serve_args"] == cfg.serve_args and rec["host_args"] == cfg.host_args
    assert rec["model_arg"] == "Qwen/Qwen2.5-Coder-1.5B-Instruct" and rec["image"] == cfg.image
    assert rec["command"].startswith("vllm serve Qwen/Qwen2.5-Coder-1.5B-Instruct --served-model-name bench")


def test_serve_command_passes_host_user(tmp_path):
    import os
    cfg = load_config(EX / "qwen2.5-coder-1.5b-instruct.toml")
    cmd = serve_command(cfg, tmp_path / "run", tmp_path / "hf")
    assert f"RCB_UID={os.getuid()}" in cmd and f"RCB_GID={os.getgid()}" in cmd


def test_default_hf_home_follows_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "custom"))
    assert default_hf_home() == tmp_path / "custom"
    monkeypatch.delenv("HF_HOME")
    assert default_hf_home() == Path.home() / ".cache" / "huggingface"


def test_prepare_hf_cache_creates_it_as_the_user(tmp_path):
    # created here, not by docker -v (which would create it owned by root)
    got = prepare_hf_cache(tmp_path / "a" / "hf")
    assert got.is_dir() and got.stat().st_uid == os.getuid() and got.is_absolute()


def test_runner_dockerfile_defaults_to_the_example_vllm_image():
    from realistic_code_bench.cli import REPO
    text = (REPO / "docker/vllm/Dockerfile").read_text()
    default = next(l.split("=", 1)[1].strip() for l in text.splitlines() if l.startswith("ARG VLLM_IMAGE="))
    assert default == load_config(REPO / "configs/examples/qwen2.5-coder-1.5b-instruct.toml").image


NV_ENTRY = "/opt/nvidia/nvidia_entrypoint.sh"


def _wrapper(tmp_path, nvidia_entrypoint):
    from realistic_code_bench.cli import REPO
    text = (REPO / "docker/vllm/entrypoint.sh").read_text()
    assert NV_ENTRY in text
    script = tmp_path / "entrypoint.sh"
    script.write_text(text.replace(NV_ENTRY, str(nvidia_entrypoint)))
    return script


def test_runner_entrypoint_runs_the_command_directly_without_nvidia_setup(tmp_path):
    script = _wrapper(tmp_path, tmp_path / "missing.sh")
    out = subprocess.run(["sh", str(script), "echo", "a b"], capture_output=True, text=True, check=True)
    assert out.stdout == "a b\n"


def test_runner_entrypoint_keeps_nvidia_setup_when_the_image_has_it(tmp_path):
    # NVIDIA images enable CUDA forward compatibility in their entrypoint; skipping it breaks
    # newer images on older drivers ("PTX was compiled with an unsupported toolchain")
    nv = tmp_path / "nv.sh"
    nv.write_text('#!/bin/sh\necho nvidia-setup\nexec "$@"\n')
    nv.chmod(0o755)
    script = _wrapper(tmp_path, nv)
    out = subprocess.run(["sh", str(script), "echo", "a b"], capture_output=True, text=True, check=True)
    assert out.stdout == "nvidia-setup\na b\n"


def test_runner_dockerfile_uses_the_entrypoint_wrapper():
    from realistic_code_bench.cli import REPO
    text = (REPO / "docker/vllm/Dockerfile").read_text()
    assert "ENTRYPOINT []" not in text and "entrypoint.sh" in text
