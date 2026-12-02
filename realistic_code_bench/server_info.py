"""Ask the server what it is, so a run records how the model was actually served."""
from __future__ import annotations

import asyncio
import json
import re
from urllib.parse import urlsplit, urlunsplit

import aiohttp


def normalize_endpoint(url: str) -> str:
    """`http://host:port`, `.../v1` and `.../v1/` all become `http://host:port/v1`.
    Without a scheme (`host:port`), http is assumed."""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    if not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


async def _get_json(session, method, url, **kw):
    try:
        async with session.request(method, url, **kw) as resp:
            if resp.status >= 300:
                return None
            return json.loads(await resp.text())
    except (aiohttp.ClientError, json.JSONDecodeError, UnicodeDecodeError, OSError, asyncio.TimeoutError):
        return None


async def probe(base_url: str, model: str, api_key: str | None = None) -> dict:
    root = base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout, headers=headers) as s:
        models = await _get_json(s, "GET", f"{base_url}/models")
        if models is None:
            raise RuntimeError(f"no answer from {base_url}/models; is the server running?")
        info = {"kind": "unknown", "models": models, "version": None, "context_length": None, "details": {}}
        entries = [m for m in models.get("data", []) if isinstance(m, dict)]
        entry = next((m for m in entries if m.get("id") == model), entries[0] if entries else {})

        version = await _get_json(s, "GET", f"{root}/version")
        if isinstance(version, dict) and "version" in version and "max_model_len" in entry:
            info.update(kind="vllm", version=version["version"], context_length=entry["max_model_len"])
            return info

        props = await _get_json(s, "GET", f"{root}/props")
        if isinstance(props, dict) and "default_generation_settings" in props:
            info.update(kind="llamacpp", version=props.get("build_info"),
                        context_length=props["default_generation_settings"].get("n_ctx"))
            info["details"] = {"has_chat_template": bool(props.get("chat_template")),
                               "total_slots": props.get("total_slots")}
            return info

        show = await _get_json(s, "POST", f"{root}/api/show", json={"model": model})
        if isinstance(show, dict) and ("parameters" in show or "model_info" in show):
            params = show.get("parameters") or ""
            num_ctx = re.search(r"^num_ctx\s+(\d+)", params, re.MULTILINE)
            model_max = next((v for k, v in (show.get("model_info") or {}).items()
                              if k.endswith(".context_length")), None)
            ver = await _get_json(s, "GET", f"{root}/api/version")
            # The context actually in use (Modelfile num_ctx, OLLAMA_CONTEXT_LENGTH or Ollama's
            # default) is reported only for a loaded model; a generate request without a prompt
            # loads it without generating anything.
            await _get_json(s, "POST", f"{root}/api/generate", json={"model": model},
                            timeout=aiohttp.ClientTimeout(total=600))  # loading can take minutes
            ps = await _get_json(s, "GET", f"{root}/api/ps")
            loaded = next((m for m in (ps or {}).get("models", []) if isinstance(m, dict)
                           and model in (m.get("name"), m.get("model"))), {})
            ctx = loaded.get("context_length") or (int(num_ctx.group(1)) if num_ctx else None)
            info.update(kind="ollama", version=(ver or {}).get("version"), context_length=ctx)
            info["details"] = {"parameters": params, "has_template": bool(show.get("template")),
                               "model_max_context": model_max}
            return info
    return info


def context_warning(info: dict, max_tokens: int, prompt_tokens: int = 1024) -> str | None:
    """A warning when long answers would be cut off by the server's context, else None."""
    ctx, need = info.get("context_length"), max_tokens + prompt_tokens
    if info.get("kind") == "ollama" and ctx is None:
        return (f"Ollama is using its default context length, which is usually much smaller than the "
                f"{need} tokens this run may need ({max_tokens} answer + prompt). Set num_ctx in the "
                f"Modelfile or OLLAMA_CONTEXT_LENGTH, or long answers are cut off silently.")
    if ctx is None or ctx >= need:
        return None
    hint = " Set num_ctx in the Modelfile or OLLAMA_CONTEXT_LENGTH." if info.get("kind") == "ollama" else ""
    return (f"The server's context is {ctx} tokens, but this run asks for up to {max_tokens} answer tokens "
            f"plus the prompt; long answers will be cut off.{hint}")
