# Tips for unified-memory machines

On machines where the CPU and GPU share one pool of memory, such as Apple-silicon-class designs and
desktop AI boxes with a GPU on the same package, vLLM's defaults can misjudge how much memory it may
use. Long benchmark runs also keep the chip busy for hours. These settings change memory use,
loading and heat, not outputs. In kit-managed mode they go in `host_args`, so they're recorded
separately from the model's recipe.

## Pin the KV-cache size

`--gpu-memory-utilization` is a fraction of the memory the driver reports as free. On unified
memory, that figure moves with everything else the system is doing, so the same setting can give
different cache sizes from run to run, or fail to start. Pin the cache instead:

```toml
host_args = ["--kv-cache-memory-bytes", "32G", "--gpu-memory-utilization", "0.60"]
```

With the cache pinned, `--gpu-memory-utilization` only gates startup. Size the cache for your
concurrency: long thinking answers times the number of requests in flight.

## Large weight shards

Eager loading (`--safetensors-load-strategy eager`) reads a whole shard into memory before copying
it. It's faster, but a single shard over about 16 GB can exhaust memory while loading. For those
models, leave the default memory-mapped loading.

## Bound prefill batches

`--max-num-batched-tokens 16384` keeps a burst of long prompts from spiking memory and power.

## Cap the GPU clock against thermal shutdowns

Hours at full load can push a small box's package past its firmware cutoff. It then powers off
without warning, and the operating system logs nothing. Capping the GPU clock costs little
throughput, and can even raise it if the run was stalling on heat:

```bash
sudo nvidia-smi -lgc 0,2000        # cap at 2000 MHz; reset with: sudo nvidia-smi -rgc
```

The cap is lost on reboot. To keep it, add a oneshot systemd unit:

```ini
# /etc/systemd/system/gpu-clock-cap.service
[Unit]
Description=Cap GPU clock (thermal protection)
After=nvidia-persistenced.service

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-smi -lgc 0,2000
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
```

Then run `sudo systemctl enable --now gpu-clock-cap`. Find the right cap for your machine by
watching temperatures and throughput under a real run. Keep the air intake clear.

## Resume after a power loss

Answers are checkpointed as they arrive. After a sudden power-off, the last checkpoint line may be
torn or full of NUL bytes. `rcb` skips such lines and asks those problems again.
