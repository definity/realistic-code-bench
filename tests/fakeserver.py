"""A tiny OpenAI-compatible server for tests."""
from __future__ import annotations

import contextlib
import json

from aiohttp import web


def chat_reply(content="```python\ndef f():\n    return 1\n```", finish="stop", tokens=10, **message_extra):
    return 200, {"choices": [{"message": {"role": "assistant", "content": content, **message_extra},
                              "finish_reason": finish}],
                 "usage": {"completion_tokens": tokens}}


class FakeServer:
    """`reply(body, n)` returns (status, json) for the n-th chat request (1-based).

    A status of "drop" closes the connection without answering.
    `routes` maps "GET /path" or "POST /path" to a (status, json-or-text) pair.
    """

    def __init__(self, reply=None, routes=None):
        self.reply = reply or (lambda body, n: chat_reply())
        self.routes = routes or {}
        self.bodies: list[dict] = []
        self.base = ""

    async def _chat(self, request):
        body = await request.json()
        self.bodies.append(body)
        status, data = self.reply(body, len(self.bodies))
        if status == "drop":  # the connection dies without a response
            request.transport.close()
            raise ConnectionResetError
        return web.json_response(data, status=status)

    def _route(self, key):
        async def handler(request):
            status, data = self.routes[key]
            if isinstance(data, str):
                return web.Response(text=data, status=status)
            return web.json_response(data, status=status)
        return handler

    @contextlib.asynccontextmanager
    async def running(self):
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self._chat)
        for key in self.routes:
            method, path = key.split(" ", 1)
            app.router.add_route(method, path, self._route(key))
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        try:
            yield self.base
        finally:
            await runner.cleanup()


def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]
