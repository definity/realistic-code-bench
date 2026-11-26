# Adding a language

MultiPL-E translates HumanEval into about 20 languages; each is a config of the
[`nuprl/MultiPL-E`](https://huggingface.co/datasets/nuprl/MultiPL-E) dataset (`humaneval-rs`,
`humaneval-java`, ...). To add one:

1. **Language entry.** In `realistic_code_bench/problems.py`, add a `Lang` to `LANGS`:
    - its key, used in `--languages` (e.g. `rs`);
    - its display name, used in the prompt;
    - its code-fence tag;
    - the dataset repo and config;
    - the pinned revision;
    - the evaluator key, which is the `language` value MultiPL-E's `containerized_eval.py`
      dispatches on, e.g. `rs`;
    - its problem count.
2. **Assembly rules.** In `realistic_code_bench/assemble.py`, extend `entry_name`, `defines` and
   `assemble`:
    - how to find the requested function's name in the prompt;
    - how to recognize that an answer defines it;
    - how to combine the answer with the prompt's header (imports, package or module lines);
    - how to remove the answer's own `main()` or tests.

   Add tests in `tests/test_assemble.py` with a real prompt and typical answers, including one
   with a `main()`.
3. **Continuation.** Check that `fallback.align_to_prompt` handles the language's syntax. Brace
   languages work as C++ and Go do; others may need a branch, with tests.
4. **Toolchain.** Install the compiler or runtime in `docker/scorer/Dockerfile`. Then add the
   language to the Docker tests in `tests/test_scorer_docker.py`, with a known-correct answer and
   a wrong one, and run `pytest -m docker`.
5. **Reports.** Add the key to `ORDER` in `realistic_code_bench/report.py`, and its column to the
   table header there, or the language's scores won't appear in `rcb report`.
6. **Docs.** Add the language and its problem count to the README.

Before relying on the scores, validate the new language: score the dataset's reference solutions
(MultiPL-E publishes them for most languages), and they should essentially all pass.
