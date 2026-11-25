"""Build a test program from a chat model's complete answer, the way a user would use it.

The model is asked for the complete function (with any imports and helpers it needs).
We take its code as written, drop only what would clash with the benchmark's own test
harness (its own main()/tests, a duplicate package clause), and add the prompt's header
(package, imports, includes) so the benchmark's tests compile against it.

If the answer does not define the requested function (e.g. it only wrote the body), the
caller falls back to treating it as a continuation of the prompt.
"""
import re

FENCE = re.compile(r"```[ \t]*([\w+#-]*)[ \t]*\n(.*?)```", re.DOTALL)


def entry_name(prompt, lang):
    """Name of the function the prompt asks for (its last signature)."""
    if lang == "cpp":
        # The prompt ends with the signature line ("... name(args) {"); comments above it
        # contain example calls, so only that line is searched.
        last = [l for l in prompt.splitlines() if l.strip()][-1]
        m = re.search(r"(\w+)\s*\(", last)
        return m.group(1) if m else None
    pat = {"py": r"^def\s+(\w+)\s*\(", "go": r"^func\s+(\w+)\s*\("}[lang]
    names = re.findall(pat, prompt, re.MULTILINE)
    return names[-1] if names else None


def defines(code, name, lang):
    pat = {
        "py": rf"^\s*def\s+{name}\s*\(",
        "go": rf"^func\s+{name}\s*\(",
        "cpp": rf"\b{name}\s*\([^;{{}}]*\)\s*(const\s*)?\{{",
    }[lang]
    return re.search(pat, code, re.MULTILINE) is not None


def pick_code(content, name, lang):
    """The fenced block that defines the function (else the longest block, else the text)."""
    blocks = [b for _, b in FENCE.findall(content)]
    if not blocks:
        return content.strip("\n")
    for b in blocks:
        if defines(b, name, lang):
            return b.strip("\n")
    return max(blocks, key=len).strip("\n")


def _block_end(code, start):
    """Index just past the brace block that opens at or after `start` (C-like syntax)."""
    i, depth, n = code.index("{", start), 0, len(code)
    while i < n:
        c = code[i]
        if c in "\"'`":
            q, i = c, i + 1
            while i < n and code[i] != q:
                i += 2 if code[i] == "\\" and q != "`" else 1
        elif code.startswith("//", i):
            i = code.find("\n", i)
            i = n if i == -1 else i
            continue
        elif code.startswith("/*", i):
            i = code.find("*/", i + 2)
            i = n if i == -1 else i + 2
            continue
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def drop_functions(code, pattern):
    """Remove top-level functions whose signature line matches `pattern`."""
    while True:
        m = re.search(pattern, code, re.MULTILINE)
        if not m:
            return code
        code = code[: m.start()] + code[_block_end(code, m.start()):]


def _go_imports(code):
    """(imports, code without package/import clauses)."""
    imports = []
    def block(m):
        imports.extend(re.findall(r'(?:\w+\s+)?"[^"]+"', m.group(1)))
        return ""
    code = re.sub(r"^import\s*\((.*?)\)", block, code, flags=re.MULTILINE | re.DOTALL)
    def single(m):
        imports.append(m.group(1))
        return ""
    code = re.sub(r'^import\s+((?:\w+\s+)?"[^"]+")\s*$', single, code, flags=re.MULTILINE)
    code = re.sub(r"^package\s+\w+\s*$", "", code, flags=re.MULTILINE)
    return imports, code


def assemble(prompt, code, lang):
    """Full program (before the benchmark's tests are appended), or None to fall back."""
    name = entry_name(prompt, lang)
    if not name or not defines(code, name, lang):
        return None
    sig = {"py": rf"^def\s+{name}\s*\(", "go": rf"^func\s+{name}\s*\(",
           "cpp": None}[lang]
    if lang == "py":
        header = prompt[: re.search(sig, prompt, re.MULTILINE).start()]
        # Drop demo code under a main guard; the benchmark calls the function itself
        code = re.split(r"^if\s+__name__\s*==", code, maxsplit=1, flags=re.MULTILINE)[0]
        return header.rstrip() + "\n\n" + code.strip() + "\n"
    if lang == "go":
        p_imports, _ = _go_imports(prompt)
        pkg = re.search(r"^package\s+\w+", prompt, re.MULTILINE).group(0)
        m_imports, body = _go_imports(code)
        body = drop_functions(body, r"^func\s+(main|Test\w*|Benchmark\w*|Example\w*)\s*\(")
        # Go rejects unused imports; drop the answer's imports that only its removed
        # main()/tests used (e.g. "reflect" for its own test function)
        def used(imp):
            alias = imp.split()[0] if " " in imp else imp.strip('"').split("/")[-1]
            return alias == "_" or re.search(rf"\b{re.escape(alias)}\.", body) is not None
        imports = list(dict.fromkeys(p_imports + [i for i in m_imports if used(i)]))
        return (pkg + "\n\nimport (\n" + "".join(f"    {i}\n" for i in imports) + ")\n\n"
                + body.strip() + "\n")
    # cpp: the prompt's includes, then the answer without its own main()
    header = "".join(l for l in prompt.splitlines(True) if l.startswith("#"))
    body = drop_functions(code, r"^\s*(int|void)\s+main\s*\(")
    # The benchmark's tests start with "}" (they expect to close the function body);
    # open a namespace for that brace to close, so main() lands at global scope.
    return header + "\n" + body.strip() + "\nnamespace bench_tests_ {\n"
