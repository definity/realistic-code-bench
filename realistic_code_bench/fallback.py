"""Continuation fallback for answers that don't define the requested function.

Some answers give only the function body, or code without the exact signature. Those are
cleaned (leftover chat-template text, thinking, fences), reshaped to continue the prompt,
and cut at the problem's stop tokens, the way completion-style benchmarks score them.

The patterns below cover the chat-template families in common use. Most servers already
strip them (a reasoning parser separates thinking; special tokens are not decoded), so
they matter only when a server is configured without those.
"""
from __future__ import annotations

import re

# Where the assistant's turn starts, when a template's role markers leak into the text.
# The first marker found (in this order) is cut after its last occurrence.
ASSISTANT_MARKERS = [
    "<|turn>model\n", "<|turn>model",                  # turn-marker style
    "<start_of_turn>model\n", "<start_of_turn>model",  # start_of_turn style
    "<|start_of_role|>assistant<|end_of_role|>",       # role/end_of_role style
    "<|im_start|>assistant\n", "<|im_start|>assistant",  # ChatML
    "<assistant></think>", "<assistant><think>", "<assistant>",  # XML-tag roles
    "<|assistant|>",
    "\n[/INST]", "[/INST]",                            # Llama-2/Mistral style
]

# Thinking that reached the answer text: paired blocks; an orphan closer (its opener was part
# of the template), keeping only what follows; an unclosed block (cut off at the token limit);
# channel-style reasoning sections.
THINK_PATTERNS = [
    (re.compile(r"<think>.*?</think>", re.DOTALL), ""),
    (re.compile(r"^.*?</think>", re.DOTALL), ""),
    (re.compile(r"<think>.*$", re.DOTALL), ""),
    (re.compile(r"<\|channel>thought\n.*?<channel\|>", re.DOTALL), ""),
]

# End-of-turn and end-of-text tokens
END_TOKENS = ["<turn|>", "<end_of_turn>", "</assistant>", "<|im_end|>", "<|end_of_text|>", "<|eot_id|>"]

# Removed before aligning: bracketed special tokens (e.g. padding) and leaked tool-call markup
CONTROL_PATTERNS = [
    (re.compile("〈\\|[A-Z_]+\\|〉"), ""),
    (re.compile(r"</?(?:arg_key|arg_value|tool_call)>.*"), ""),
]

FENCE_PATTERNS = [
    re.compile(r"```(?:python|cpp|c\+\+|go|golang)\s*\n(.*?)```", re.DOTALL),
    re.compile(r"```\s*\n(.*?)```", re.DOTALL),
]

QUOTES = ('"' * 3, "'" * 3)


def strip_chat_artifacts(text: str) -> str:
    for marker in ASSISTANT_MARKERS:
        idx = text.rfind(marker)
        if idx != -1:
            text = text[idx + len(marker):]
            break
    for pat, repl in THINK_PATTERNS:
        text = pat.sub(repl, text)
    for tok in END_TOKENS:
        text = text.replace(tok, "")
    return text.lstrip("\n\r").rstrip()


def extract_code(text: str) -> str:
    for pat in FENCE_PATTERNS:
        matches = pat.findall(text)
        if matches:
            return matches[0].lstrip("\n\r").rstrip()
    return "\n".join(line for line in text.split("\n") if not line.strip().startswith("```"))


def stop_at(text: str, stop_tokens: list[str]) -> str:
    end = len(text)
    for tok in stop_tokens:
        i = text.find(tok)
        if i != -1 and i < end:
            end = i
    return text[:end]


def align_to_prompt(code: str, prompt: str) -> str:
    """Reshape an answer so it continues the prompt.

    Chat models often rewrite the whole function and write the first body line flush-left.
    """
    for pat, repl in CONTROL_PATTERNS:
        code = pat.sub(repl, code)
    lines = code.split("\n")
    last_prompt_line = prompt.rstrip().split("\n")[-1]
    if prompt.rstrip().endswith(QUOTES):
        indent = re.match(r"[ \t]*", last_prompt_line).group(0) or "    "
        names = re.findall(r"^def\s+(\w+)\s*\(", prompt, flags=re.M)
        if names:
            sig = re.compile(r"^\s*def\s+" + re.escape(names[-1]) + r"\s*\(")
            start = next((i for i, line in enumerate(lines) if sig.match(line)), None)
            if start is not None:
                imports = [l.strip() for l in lines[:start] if l.startswith(("import ", "from "))]
                i = start
                while i < len(lines) and not lines[i].rstrip().endswith(":"):
                    i += 1
                i += 1
                while i < len(lines) and not lines[i].strip():
                    i += 1
                if i < len(lines) and lines[i].lstrip()[:3] in QUOTES:
                    quote = lines[i].lstrip()[:3]
                    if lines[i].count(quote) < 2:
                        i += 1
                        while i < len(lines) and quote not in lines[i]:
                            i += 1
                    i += 1
                lines = [indent + imp for imp in imports] + lines[i:]
        body = [k for k, line in enumerate(lines) if line.strip()]
        if body and not lines[body[0]][:1].isspace():
            if body[1:] and all(lines[k][:1].isspace() for k in body[1:]):
                lines[body[0]] = indent + lines[body[0]]
            else:
                lines = [indent + line if line.strip() else line for line in lines]
        return "\n".join(lines)
    anchor = last_prompt_line.strip()
    start = next((i for i, line in enumerate(lines) if line.strip() == anchor), None)
    if start is None:
        name = re.search(r"(\w+)\s*\(", anchor)
        if name:
            sig = re.compile(re.escape(name.group(1)) + r"\s*\(")
            start = next(
                (i for i, line in enumerate(lines)
                 if line[:1] and not line[:1].isspace() and sig.search(line)
                 and (line.rstrip().endswith("{") or lines[i + 1:i + 2] == ["{"])),
                None,
            )
            if start is not None and not lines[start].rstrip().endswith("{"):
                start += 1
    if start is not None:
        lines = lines[start + 1:]
    # Some answers repeat only the opening brace, which would nest the body in an extra block
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is not None and lines[first].strip() == "{":
        lines = lines[first + 1:]
    # Indent flush-left body lines so inner blocks and comments don't hit column-0 stop
    # tokens ("\n}" in C++, "\n// " in Go), and end the body with the function's closing
    # brace at column 0: C++ stop tokens cut there (its tests supply "}"), Go keeps it
    # (its tests start with "func Test..."), so add it if the answer omitted it.
    depth, close = 1, None
    for i, line in enumerate(lines):
        depth += line.count("{") - line.count("}")
        if depth <= 0:
            close = i
            break
    end = close if close is not None else len(lines)
    body = ["    " + line if line.strip() and not line[:1].isspace() else line for line in lines[:end]]
    if close is None:
        tail = ["}"]
    elif lines[close].strip() == "}":
        tail = ["}"] + lines[close + 1:]
    else:
        tail = lines[close:]
    return "\n".join(body + tail)


def continuation(prompt: str, content: str, stop_tokens: list[str]) -> str:
    """Program = prompt + the answer aligned to continue it, cut at the stop tokens."""
    code = align_to_prompt(extract_code(strip_chat_artifacts(content)), prompt)
    if code and not code.startswith("\n"):
        code = "\n" + code
    return prompt + stop_at(code, stop_tokens)
