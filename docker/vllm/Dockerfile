# Runner image: the chosen vLLM image plus this kit, so the client can run next to the server
# inside a container with no network. Built by `rcb setup --vllm-image IMAGE`.
ARG VLLM_IMAGE
FROM ${VLLM_IMAGE}
COPY pyproject.toml README.md LICENSE /opt/realistic-code-bench/
COPY realistic_code_bench /opt/realistic-code-bench/realistic_code_bench
RUN pip install --no-cache-dir --no-deps /opt/realistic-code-bench
ENTRYPOINT []
