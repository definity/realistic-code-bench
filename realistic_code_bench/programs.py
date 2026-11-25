"""Turn a chat answer into the program that is run against the benchmark's tests."""
from __future__ import annotations

from .assemble import assemble, entry_name, pick_code
from .fallback import continuation, extract_code, strip_chat_artifacts
from .problems import Problem


def build_program(problem: Problem, lang: str, content: str) -> tuple[str, str]:
    """(program, mode): the answer's complete function as written, else a continuation."""
    cleaned = content if "```" in content else extract_code(strip_chat_artifacts(content))
    name = entry_name(problem.prompt, lang)
    program = assemble(problem.prompt, pick_code(cleaned, name, lang), lang) if name else None
    if program is not None:
        return program, "complete"
    return continuation(problem.prompt, content, problem.stop_tokens), "continuation"
