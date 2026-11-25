# Scorer image: MultiPL-E's own evaluators with Python, C++ and Go toolchains.
# Ubuntu 24.04 gives Go 1.22, g++ 13 and Python 3.12.
# Build from the repository root: docker build -f docker/scorer/Dockerfile -t realistic-code-bench-scorer:0.1.0 .
FROM ubuntu:24.04
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-tqdm python3-numpy g++ golang-go ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY third_party/multipl-e/src /code
WORKDIR /code
ENTRYPOINT ["python3", "main.py"]
