# Runner image: the chosen vLLM image plus realistic-code-bench, so the client can run next to the
# server inside a container with no network. Built by `rcb setup --vllm-image IMAGE`, which sets VLLM_IMAGE.
ARG VLLM_IMAGE=vllm/vllm-openai:v0.34.0
FROM ${VLLM_IMAGE}
COPY pyproject.toml README.md LICENSE /opt/realistic-code-bench/
COPY realistic_code_bench /opt/realistic-code-bench/realistic_code_bench
RUN pip install --no-cache-dir --no-deps --root-user-action=ignore /opt/realistic-code-bench
COPY --chmod=755 docker/vllm/entrypoint.sh /opt/realistic-code-bench/entrypoint.sh
ENTRYPOINT ["/opt/realistic-code-bench/entrypoint.sh"]
