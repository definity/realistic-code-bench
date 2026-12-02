# realistic-code-bench

Coding scores for local models, measured the way the models are actually used.

`rcb` asks a model to solve HumanEval's 164 problems in Python, C++ and Go through its normal
OpenAI-compatible chat endpoint: vLLM, Ollama, llama.cpp server, or anything else that serves
`/v1/chat/completions`. The model keeps its default thinking mode and sampling. The answers run
against the benchmark's tests in a locked-down container.

The method is the point of this project. The code makes it easy to repeat.

## 1. What "realistic" means

Many published code scores for local models come from setups that differ from real use:

- **Raw completion prompts.** A bare function signature for the model to continue, as with a base
  model. Chat models answer differently through their chat template.
- **Forced settings.** Greedy decoding, thinking switched off, or sampling that overrides the
  model's recommended defaults.
- **Small budgets.** A thinking model can need 5,000–10,000 tokens on a hard problem. A 768- or
  1,024-token cap cuts the reasoning off and scores what is left.
- **Harness quirks.** A missing chat-template feature, reasoning text left in the answer, or the
  model's own `main()` clashing with the test file. Each costs points unrelated to coding ability.

`rcb` instead:

- serves the model normally, with its chat template and reasoning parser;
- sends one plain request: *"Complete the following Python function. Reply with the complete
  function in a single code block, including any imports and helper functions it needs."*,
  followed by the problem;
- sends no sampling settings unless asked, so the server applies the model's defaults;
- allows a budget large enough for long reasoning;
- uses the code in the answer as written;
- records the server setup with every run, so each score traces back to its exact configuration.

## 2. Comparison with other tools

Other tools cover parts of this, but none does all of it together: the model's normal chat
endpoint, its own sampling and thinking defaults, reasoning-sized budgets, C++ and Go as well as
Python, a record of the server setup, and sandboxed scoring. Each project was checked against its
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
editing harness together. Inspect's HumanEval is closest in spirit, but covers only Python. `rcb`
measures one narrower thing: everyday function-writing in several languages, with the model served
as it is used. It does not replace harder or agentic benchmarks.

## 3. Quick start

Requirements: Linux, Python 3.10+ and Docker. The scorer image builds locally in about a minute
and takes about 650 MB. The GPU examples below assume an NVIDIA GPU and the NVIDIA Container
Toolkit.

```bash
git clone https://github.com/definity/realistic-code-bench
cd realistic-code-bench
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
rcb setup                     # builds the scorer image
```

For managed vLLM runs, also build the runner image on the vLLM image the config names:

```bash
rcb setup --vllm-image vllm/vllm-openai:v0.34.0
```

Optional, on NVIDIA systems such as DGX Spark (GB10): NVIDIA's NGC vLLM image is built and
supported by NVIDIA for its hardware. To use it, build the runner on it and set `image` in the
config's `[vllm]` section to the same name:

```bash
rcb setup --vllm-image nvcr.io/nvidia/vllm:26.11-py3
```

### A model that is already served

llama.cpp server, with a model that doesn't think (4 slots of 8,192 tokens each):

```bash
pip install huggingface_hub   # provides the hf command
hf download Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF \
  qwen2.5-coder-1.5b-instruct-q8_0.gguf \
  --local-dir models

docker run -d --name llamacpp --gpus all \
  -p 127.0.0.1:8080:8080 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/ggml-org/llama.cpp:server-cuda \
  -m /models/qwen2.5-coder-1.5b-instruct-q8_0.gguf \
  --jinja -c 32768 -np 4 -ngl 99 \
  --host 0.0.0.0 --port 8080

rcb run \
  --endpoint http://localhost:8080 \
  --model qwen2.5-coder-1.5b \
  --max-tokens 4096 \
  --temperature 0.2 \
  --out runs/qwen-coder-llamacpp
```

Ollama, with a context large enough for the answers (its default is small):

```bash
OLLAMA_CONTEXT_LENGTH=8192 ollama serve   # or set num_ctx in a Modelfile
ollama pull qwen2.5-coder:1.5b

rcb run \
  --endpoint http://localhost:11434 \
  --model qwen2.5-coder:1.5b \
  --max-tokens 4096 \
  --temperature 0.2 \
  --out runs/qwen-coder-ollama
```

vLLM, with a thinking model and its reasoning parser:

```bash
docker run -d --name vllm --gpus all --ipc=host \
  -p 127.0.0.1:8000:8000 \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e HF_HOME=/hf \
  -v ~/.cache/huggingface:/hf \
  vllm/vllm-openai:v0.34.0 \
  deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --reasoning-parser deepseek_r1 \
  --max-model-len 40960

rcb run \
  --endpoint http://localhost:8000 \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --max-tokens 32768 \
  --out runs/r1-distill
```

### Managed vLLM

With `--vllm`, `rcb` starts vLLM itself and records the exact launch command. It needs the runner
image from `rcb setup --vllm-image` for the config's vLLM image. Weights download as the current
user into the Hugging Face cache (`$HF_HOME`, or `~/.cache/huggingface`):

```bash
rcb run \
  --vllm configs/examples/qwen2.5-coder-1.5b-instruct.toml \
  --out runs/qwen-coder-vllm
```

The vLLM container has no network, but it runs with `--ipc host`, which PyTorch needs for shared
memory: it shares the host's IPC namespace (shared memory segments, message queues). It runs only
the model server and `rcb`'s client, never generated code.

### Reports

```bash
# Score table, with a difference row when given two runs
rcb report runs/qwen-coder-llamacpp runs/qwen-coder-vllm

# "How these scores were produced"
rcb report --method runs/qwen-coder-vllm
```

### Options

- `--limit 20`: a quick smoke test.
- `--languages py,go`: choose the languages.
- `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'`: pass server-specific
  options.
- `--deadline-hours 12`: stop the run after that long.
- `--concurrency 8`: requests in flight (default 16).
- `--label NAME`, `--hardware-note TEXT`: shown in reports.
- `--api-key KEY`: for servers that need one (default: `$OPENAI_API_KEY`; never saved).
- `--no-score`: only collect answers; score them later with `rcb score runs/NAME`.

Every answer is saved as it arrives. Ctrl-C, `--deadline-hours`, or a request that keeps failing
stops the run with its answers kept, and rerunning the same command resumes it. Requests that fail
with a server error or a dropped connection are retried a few times first. A run directory keeps
its model and request settings: rerunning it with different ones is refused, so use a new
`--out`.

## 4. Server setup

A score is only as realistic as the server behind it. Before a long run, check:

- **Chat template.** Use the model's own template, which most servers read from the model files.
  Override it only if the model's documentation says to.
- **Thinking.** Keep the model's default. To compare thinking on and off, make two labeled runs.
- **Reasoning parser.** With vLLM, serve thinking models with their `--reasoning-parser` so the
  reasoning arrives separately from the answer. `rcb` removes leftover thinking only from
  answers without a code block, so the parser is the reliable way.
- **Sampling.** vLLM applies the model's `generation_config.json`, Ollama the Modelfile's
  parameters, and llama.cpp its own launch flags, which may not match the model card. `rcb`
  records what each server reports and sends nothing that was not requested.
- **Context length.** It must hold the prompt plus `--max-tokens`. Ollama's default context is
  small: set `num_ctx` in a Modelfile or `OLLAMA_CONTEXT_LENGTH`. `rcb` warns when the context
  looks too small. With llama.cpp, `-c` is shared across parallel slots unless configured
  otherwise.

Per server:

- **vLLM:** use the model card's recommended options. In managed mode, `serve_args` holds
  those options and is published with the scores; `host_args` holds machine tuning such as memory
  limits or loading strategy, recorded separately. See
  [docs/unified-memory.md](docs/unified-memory.md) for unified-memory machines.
- **Ollama:** set the context and keep the Modelfile's sampling. The endpoint is
  `http://host:11434`.
- **llama.cpp server:** start it with `--jinja` to use the model's chat template, plus the model
  card's sampling flags and a large enough `-c`.

## 5. Default settings

- **One answer per problem (n=1),** as a user gets. `--n` asks for more.
- **Token budget:** 32,768 for thinking models, 4,096 for others. Answers that hit the limit are
  counted and reported, never dropped.
- **Temperature 0.2 for models without thinking,** the usual setting for code benchmarks of
  instruct models. Thinking models keep their own defaults, which their authors tune and usually
  ask users to keep.
- **Concurrency:** 16 requests at a time (`--concurrency`). All languages share one limit, which
  keeps the server busy through the slow tail of long answers. Lower it on memory-tight machines.

## 6. Scoring

1. **The complete function as written.** `rcb` takes the code block that defines the requested
   function, with any imports and helpers. It adds the problem's file header (Python imports, C++
   includes, the Go package clause and imports) and removes the model's own `main()` and test
   functions, which would clash with the benchmark's tests. For Go, it also drops imports used
   only by the removed functions.
2. **A fallback for partial answers.** An answer that doesn't define the function, such as a bare
   body, is cleaned of leftover chat-template tokens, thinking and fences, placed under the
   problem's signature, and cut at the problem's stop tokens. Reports count complete answers and
   continuations separately.
3. **The benchmark authors' own evaluators.** Programs run against the tests with
   [MultiPL-E](https://github.com/nuprl/MultiPL-E)'s evaluators, vendored in
   `third_party/multipl-e`. Each problem runs in its own container, so a program can only affect
   its own result. The container has:
    - no network;
    - an unprivileged user, every capability dropped, and no-new-privileges;
    - a read-only root filesystem;
    - memory, swap, process and scratch-space limits;
    - no writable mount: its only mount is that problem's input, read-only.

   The result comes back on the container's output, size-capped, and is accepted only if it
   covers exactly the programs that were sent. Generated code never runs on the host.

Problems:

- **Python:** OpenAI's [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval), 164
  problems.
- **C++ and Go:** [MultiPL-E](https://huggingface.co/datasets/nuprl/MultiPL-E)'s translations of
  HumanEval: 161 problems in C++ and 154 in Go.

Both datasets are pinned to a fixed revision, recorded in every run.

## 7. Reading results

- **Noise.** With one answer per problem, one problem is worth 0.61 points in Python (1/164), 0.62
  in C++ (1/161) and 0.65 in Go (1/154). Differences of a point or two are within run-to-run
  noise. Compare averages over languages, or use `--n`.
- **Limit hits** are answers still going when the budget ran out. A few on hard problems is normal
  for thinking models; many means the budget or the server's context is too small.
- **Empty** answers have no text outside the reasoning, usually because the model was still
  thinking when the budget ran out. They score as failures.
- **Tokens per answer** include reasoning, so they show how much a model thinks, which matters for
  speed as much as for the score.
- **Continuations.** A high count means the model often skips writing the full function, so its
  score depends more on the fallback and is less like what a user sees.

## 8. Pitfalls avoided

- Scoring a chat model with raw completion prompts.
- Forcing thinking on or off, or overriding the model's sampling, without saying so.
- Budgets that cut reasoning off, with those answers silently counted as wrong.
- Ollama's small default context truncating long answers without an error.
- Serving a thinking model without its reasoning parser, so the reasoning lands in the answer.
- Dropping a body-only answer instead of placing it under the signature.
- The model's own `main()` or tests clashing with the benchmark's test file.
- Running model-written code on the host.

## 9. Adding a language

See [docs/adding-a-language.md](docs/adding-a-language.md). MultiPL-E has translations for about 20
languages. Each needs a language entry, assembly rules with tests, and its toolchain in the scorer
image.

## 10. Licenses

- This project: MIT ([LICENSE](LICENSE)).
- `third_party/multipl-e/`: MultiPL-E's evaluators, under MultiPL-E's license: BSD 3-clause with
  an added clause that its contents may not be used as training data for machine-learning models.
- The datasets download at run time under their own terms: OpenAI HumanEval is MIT, and
  MultiPL-E's dataset is under the license above.
