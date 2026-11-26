#!/bin/sh
# Runs the given command. NVIDIA's NGC images do setup in their own entrypoint, including CUDA
# forward compatibility for images newer than the host driver, so keep it when it's there.
# (vllm/vllm-openai's entrypoint is `vllm serve`, which is why the base entrypoint isn't kept as is.)
if [ -x /opt/nvidia/nvidia_entrypoint.sh ]; then
    exec /opt/nvidia/nvidia_entrypoint.sh "$@"
fi
exec "$@"
