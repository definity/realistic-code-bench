import asyncio

import pytest

from realistic_code_bench.server_info import context_warning, normalize_endpoint, probe

from fakeserver import FakeServer

MODELS = {"object": "list", "data": [{"id": "m", "object": "model"}]}


def probe_with(routes):
    async def go():
        srv = FakeServer(routes=routes)
        async with srv.running() as base:
            return await probe(base + "/v1", "m")
    return asyncio.run(go())


@pytest.mark.parametrize("url", ["http://h:8000", "http://h:8000/", "http://h:8000/v1", "http://h:8000/v1/",
                                 "h:8000", "h:8000/v1", " h:8000/ "])
def test_normalize_endpoint(url):
    assert normalize_endpoint(url) == "http://h:8000/v1"


def test_normalize_endpoint_keeps_https():
    assert normalize_endpoint("https://api.example.com/v1") == "https://api.example.com/v1"


def test_vllm_detected():
    info = probe_with({"GET /v1/models": (200, {"data": [{"id": "other", "max_model_len": 4096},
                                                         {"id": "m", "max_model_len": 131072}]}),
                       "GET /version": (200, {"version": "0.34.0"})})
    assert (info["kind"], info["version"], info["context_length"]) == ("vllm", "0.34.0", 131072)


def test_llamacpp_detected():
    info = probe_with({"GET /v1/models": (200, MODELS),
                       "GET /props": (200, {"default_generation_settings": {"n_ctx": 8192},
                                            "chat_template": "{{ x }}", "total_slots": 2,
                                            "build_info": "b6000"})})
    assert (info["kind"], info["context_length"]) == ("llamacpp", 8192)
    assert info["details"]["has_chat_template"] is True and info["details"]["total_slots"] == 2
    assert info["version"] == "b6000"


def test_ollama_detected_with_num_ctx():
    info = probe_with({"GET /v1/models": (200, MODELS),
                       "POST /api/show": (200, {"parameters": "num_ctx 8192\ntemperature 0.6",
                                                "template": "{{ .Prompt }}",
                                                "model_info": {"llama.context_length": 131072}}),
                       "GET /api/version": (200, {"version": "0.12.0"})})
    assert (info["kind"], info["context_length"], info["version"]) == ("ollama", 8192, "0.12.0")
    assert info["details"]["model_max_context"] == 131072
    assert "temperature 0.6" in info["details"]["parameters"]


def test_ollama_without_num_ctx_has_unknown_context():
    info = probe_with({"GET /v1/models": (200, MODELS),
                       "POST /api/show": (200, {"parameters": "", "model_info": {"qwen2.context_length": 32768}})})
    assert info["kind"] == "ollama" and info["context_length"] is None


def test_unknown_server_records_models_only():
    info = probe_with({"GET /v1/models": (200, MODELS), "GET /version": (200, "not json")})
    assert info["kind"] == "unknown" and info["models"] == MODELS and info["context_length"] is None


def test_unreachable_server_raises():
    with pytest.raises(RuntimeError, match="/v1/models"):
        asyncio.run(probe("http://127.0.0.1:9/v1", "m"))


def test_context_warning_small_ollama():
    w = context_warning({"kind": "ollama", "context_length": 4096}, max_tokens=32768)
    assert w and "4096" in w and "32768" in w and "num_ctx" in w


def test_context_warning_ollama_default_context():
    w = context_warning({"kind": "ollama", "context_length": None}, max_tokens=4096)
    assert w and "num_ctx" in w


def test_no_warning_when_context_fits():
    assert context_warning({"kind": "vllm", "context_length": 131072}, max_tokens=32768) is None


def test_no_warning_when_unknown():
    assert context_warning({"kind": "unknown", "context_length": None}, max_tokens=32768) is None


def test_ollama_context_from_loaded_model_when_set_by_env():
    """OLLAMA_CONTEXT_LENGTH leaves no num_ctx in /api/show; /api/ps reports the loaded context."""
    info = probe_with({"GET /v1/models": (200, MODELS),
                       "POST /api/show": (200, {"parameters": "", "model_info": {"qwen2.context_length": 32768}}),
                       "POST /api/generate": (200, {"done": True}),
                       "GET /api/ps": (200, {"models": [{"name": "other", "context_length": 2048},
                                                        {"name": "m", "model": "m", "context_length": 8192}]})})
    assert info["kind"] == "ollama" and info["context_length"] == 8192


def test_slow_answer_counts_as_no_answer():
    import aiohttp
    from aiohttp import web
    from realistic_code_bench.server_info import _get_json

    async def go():
        async def slow(request):
            await asyncio.sleep(1)
            return web.json_response({})
        app = web.Application()
        app.router.add_get("/slow", slow)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=0.1)) as s:
                return await _get_json(s, "GET", f"http://127.0.0.1:{port}/slow")
        finally:
            await runner.cleanup()
    assert asyncio.run(go()) is None
