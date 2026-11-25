# realistic-code-bench

Coding scores for local models that match what you actually get when you use them.

`rcb` asks a model to write functions for HumanEval's 164 problems, in Python, C++ and Go, through its
normal OpenAI-compatible chat endpoint (vLLM, Ollama, llama.cpp server or anything else that speaks
`/v1/chat/completions`). It sends the model the request with its own default thinking mode and
sampling. Then it runs the answers against the benchmark's tests inside a locked-down container.

The point of the kit is the method, which this README explains. The code exists to make the method
easy to repeat.

## 1. What "realistic" means here

Most published code scores for local models were not produced the way people run those models:

- **Raw completion prompts.** Many harnesses feed the model a bare function signature and let it
  continue, like a base model. Chat models are used through a chat template, and they answer
  differently, usually better and sometimes worse.
- **Forced settings.** Harnesses often force greedy decoding, turn thinking off, or override the
  model's recommended sampling. Users don't.
- **Budgets that are too small.** A thinking model may need 5,000–10,000 tokens on a hard problem. A
  768- or 1,024-token cap cuts its reasoning off and scores the stump.
- **Harness quirks.** A missing chat-template feature, unstripped reasoning text, or a model's own
  `main()` clashing with the test file can each cost points that have nothing to do with the
  model's coding.

`rcb` does it the way a user would:

- The model is served normally, with its chat template and reasoning parser.
- It gets one plain request: *"Complete the following Python function. Reply with the complete
  function in a single code block, including any imports and helper functions it needs."*,
  followed by the problem.
- No sampling settings are sent unless you choose them, so the server applies the model's
  defaults.
- The budget is large enough for long reasoning.
- The code in the answer is used as written.

Every run records how the server was set up, so a score can always be traced back to the exact
configuration that produced it.

## 2. How this differs from other tools

No other tool we found does all of these together:

- uses the model's normal chat endpoint;
- keeps the model's own sampling and thinking defaults;
- allows token budgets big enough for reasoning models;
- covers C++ and Go as well as Python;
- records what the server actually ran;
- scores in a sandbox.

Each of these exists somewhere, but not all in one tool. Checked against each project's
documentation and source in November 2026:

| Tool | Languages | How the model is asked | Sampling and length | Generated code runs in |
|---|---|---|---|---|
| [EvalPlus](https://github.com/evalplus/evalplus) | Python | Chat: "self-contained Python script" | Always sends a temperature (0 with `--greedy`); 768 new tokens by default | A local process by default; Docker optional |
| [Inspect Evals HumanEval](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/src/inspect_evals/humaneval/humaneval.py) | Python | Chat instruction | Model defaults | Docker sandbox |
| [BigCode harness](https://github.com/bigcode-project/bigcode-evaluation-harness) / [MultiPL-E](https://github.com/nuprl/MultiPL-E) scripts | Many | Raw completion prompts | Set by the harness | Local, or their container |
| [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) | Python (contest problems) | Chat, configurable per model | n=10, temperature 0.2 | Local |
| [BigCodeBench](https://github.com/bigcode-project/bigcodebench) | Python | Chat ("Instruct" split) | Set by the user | A remote API by default; repo archived July 2026 |
| [Aider polyglot](https://github.com/Aider-AI/aider/blob/main/benchmark/README.md) | C++, Go, Java, JS, Python, Rust | Through aider's file-edit formats, with more than one try | Set by aider | Docker |

Aider polyglot is the most realistic test of agentic editing, but it scores the model and aider's
editing harness together. Inspect's HumanEval is closest in spirit, but it covers Python only.
`rcb` answers a narrower question: what a local model scores on everyday function-writing in
several languages, served the way you serve it. It doesn't replace harder or agentic benchmarks.

## 3. Quick start

You need Linux or macOS, Python 3.10+ and Docker. The scorer image is built locally, in about a
minute, and is around 650 MB.

```bash
git clone https://github.com/definity/realistic-code-bench
cd realistic-code-bench
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
rcb setup                     # builds the scorer image
```

**A model you already serve.** Here's llama.cpp's server, with a model that doesn't think:

```bash
hf download Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF qwen2.5-coder-1.5b-instruct-q8_0.gguf --local-dir models
docker run -d --name llamacpp --gpus all -p 127.0.0.1:8080:8080 -v "$PWD/models:/models:ro" \
  ghcr.io/ggml-org/llama.cpp:server-cuda -m /models/qwen2.5-coder-1.5b-instruct-q8_0.gguf \
  --jinja -c 32768 -np 4 -ngl 99 --host 0.0.0.0 --port 8080   # 4 slots of 8,192 tokens each
rcb run --endpoint http://localhost:8080 --model qwen2.5-coder-1.5b \
  --max-tokens 4096 --temperature 0.2 --out runs/qwen-coder-llamacpp
```

Ollama works the same way, with its own endpoint and model name:

```bash
rcb run --endpoint http://localhost:11434 --model qwen2.5-coder:1.5b \
  --max-tokens 4096 --temperature 0.2 --out runs/qwen-coder-ollama
```

Here's vLLM, with a thinking model:

```bash
rcb run --endpoint http://localhost:8000 --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --max-tokens 32768 --out runs/r1-distill
```

**Let the kit start vLLM.** This records the exact launch command. The weights are downloaded,
as your own user, into your Hugging Face cache (`$HF_HOME`, or `~/.cache/huggingface`):

```bash
rcb setup --vllm-image vllm/vllm-openai:v0.34.0
rcb run --vllm configs/examples/qwen2.5-coder-1.5b-instruct.toml --out runs/qwen-coder-vllm
```

**Reports:**

```bash
rcb report runs/qwen-coder-llamacpp runs/qwen-coder-vllm   # table, with a difference row for two runs
rcb report --method runs/qwen-coder-vllm                   # "how these scores were produced"
```

Some useful options:

- `--limit 20` runs a quick smoke test.
- `--languages py,go` picks the languages.
- `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'` passes server-specific
  options.
- `--deadline-hours 12` stops a run after that long.

An interrupted run resumes when you run the same command again. Every answer is saved as soon as
it arrives. A request that fails with a server error or a dropped connection is retried a few
times before the run stops.

## 4. Getting the server right

A score is only as realistic as the server setup. Before a long run, check these:

- **Chat template.** Use the model's own template. Most servers take it from the model's files.
  Don't override it unless the model's documentation says to.
- **Thinking.** Leave the model's default. If a model thinks by default, score it thinking; if it
  doesn't, don't force it on. If you want both, make two runs and label them.
- **Reasoning parser.** With vLLM, start thinking models with the model's `--reasoning-parser`, so
  the reasoning arrives separately and isn't mistaken for the answer. The kit removes leftover
  thinking only from answers without a code block, so the parser is the reliable way.
- **Sampling.** vLLM applies the model's `generation_config.json`. Ollama applies the Modelfile's
  parameters. llama.cpp applies its own launch flags, which may not match the model card. `rcb`
  records what each server reports, and sends nothing you didn't ask for.
- **Context length.** It must hold the prompt plus `--max-tokens`. Ollama's default context is
  small, so set `num_ctx` in a Modelfile or `OLLAMA_CONTEXT_LENGTH`; `rcb` warns when the context
  looks too small. With llama.cpp, `-c` is shared across parallel slots unless the server is told
  otherwise.

Per server:

- **vLLM:** serve with the model card's recommended options. In kit-managed mode, `serve_args`
  holds those options and is published with the scores. `host_args` holds machine tuning, such as
  memory limits or loading strategy, and is recorded separately. See
  [docs/unified-memory.md](docs/unified-memory.md) for unified-memory machines.
- **Ollama:** set the context and keep the Modelfile's sampling. The endpoint is
  `http://host:11434`.
- **llama.cpp server:** start it with `--jinja` so it uses the model's chat template, plus the
  model card's sampling flags and a large enough `-c`.

## 5. Settings and why

- **One answer per problem (n=1).** That's what a user gets. Use `--n` for more.
- **Token budget:** 32,768 for thinking models and 4,096 for others. Answers that hit the limit
  are counted and reported, never dropped.
- **Temperature 0.2 for models without thinking,** the usual setting for code benchmarks of
  instruct models. Thinking models keep their own defaults, which their authors tune and usually
  ask users to keep.
- **Concurrency:** 16 requests at a time by default. All languages run together over one shared
  limit, which keeps the server busy through the slow tail of long answers. On memory-tight
  machines, lower it.

## 6. How answers are scored

1. **The complete function as written.** The kit takes the code block that defines the requested
   function, with any imports and helpers the model wrote. It adds the problem's file header
   (Python imports, C++ includes, the Go package clause and imports). It removes the model's own
   `main()` and test functions, which would clash with the benchmark's tests. For Go, it also drops
   imports that only those removed functions used.
2. **A fallback for partial answers.** If the answer doesn't define the function, for example
   because it wrote only the body, the code is cleaned up: leftover chat-template tokens, thinking
   and fences are removed. It's then reshaped to continue the problem's signature, and cut at the
   problem's stop tokens. The report counts complete answers and continuations separately.
3. **The benchmark authors' own evaluators.** Programs run against the tests with
   [MultiPL-E](https://github.com/nuprl/MultiPL-E)'s evaluators, vendored in `third_party/multipl-e`,
   Each problem runs in its own container, so a program can only affect its own problem's
   result. The container has:
    - no network;
    - an unprivileged user with every capability dropped and no-new-privileges;
    - a read-only root filesystem;
    - memory, swap, process and scratch-space limits;
    - no writable mount: its only mount is that problem's input, read-only.

   The result comes back on the container's output, size-capped, and is accepted only if it
   covers exactly the programs that were sent. Generated code never runs on your machine.

The problems come from two places:

- **Python:** OpenAI's [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval), 164
  problems.
- **C++ and Go:** [MultiPL-E](https://huggingface.co/datasets/nuprl/MultiPL-E)'s translations of
  HumanEval. 161 of the 164 problems survive translation to C++, and 154 to Go.

Both datasets are pinned to a fixed revision, and the revision is recorded in every run.

## 7. Reading results

- **Noise.** With one answer per problem, a single problem is worth 0.61 points in Python (1/164),
  0.62 in C++ (1/161) and 0.65 in Go (1/154). Differences of a point or two between runs are within
  run-to-run noise. Compare averages over languages, or use `--n`.
- **Limit hits** mean the model was still going when the budget ran out. A few on hard problems is
  normal for thinking models. Many means the budget, or the server's context, is too small.
- **Tokens per answer** includes reasoning. It shows how much a model thinks, which matters for
  speed as much as for the score.
- **Continuations.** A high count means the model often skips writing the full function. Its score
  then depends more on the fallback, so it is less like what a user sees.

## 8. Pitfalls this method avoids

- Scoring a chat model with raw completion prompts.
- Forcing thinking on or off, or overriding the model's sampling, without saying so.
- Budgets that cut reasoning off, and silently counting those answers as wrong.
- Ollama's small default context truncating long answers without an error.
- Serving a thinking model without its reasoning parser, so its reasoning lands in the answer.
- Dropping a body-only answer instead of placing it under the signature.
- The model's own `main()` or tests clashing with the benchmark's test file.
- Running model-written code on the host.

## 9. Adding a language

See [docs/adding-a-language.md](docs/adding-a-language.md). MultiPL-E has translations for about 20
languages. Each one needs a language entry, assembly rules (with tests), and its toolchain in the
scorer image.

## 10. Licenses

- This kit: MIT ([LICENSE](LICENSE)).
- `third_party/multipl-e/`: MultiPL-E's evaluators, under MultiPL-E's license. That's BSD 3-clause
  with an added clause that its contents may not be used as training data for machine-learning
  models.
- The datasets are downloaded at run time under their own terms: OpenAI HumanEval is MIT, and
  MultiPL-E's dataset is under the license above.
