# Qwen3.5-9B on an NVIDIA L4

Short serving check of the official BF16 `Qwen/Qwen3.5-9B` checkpoint on a sigle NVIDIA L4.

## Overview

The GPU is one **NVIDIA L4**, 23,034 MiB, a 72 W card with about 300 GB/s of memory bandwidth.

The server was `vllm/vllm-openai:nightly` (vLLM `0.34.1rc1`, CUDA 13.0 in the image) in container `vllm-qwen35-9b`. It served the official `Qwen/Qwen3.5-9B` weights, text only. The files were about 19 GB and the GPU used about 19.7 GB of 23 GB.

Two limits were required for that load:

- Context was capped at **8,192** tokens. The native 262,144-token context does not fit beside the BF16 weights.
- Concurrent sequences were capped at **32**. The default of 256 is larger than the Mamba cache that fits in the remaining memory.

The runs show how this BF16 server behaves when a few short requests run at once.


## How to run

```bash
sudo docker pull vllm/vllm-openai:nightly

sudo docker rm -f vllm-qwen35-9b
sudo docker run -d --name vllm-qwen35-9b \
  --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -v /mnt/local:/mnt/local \
  -e HF_HOME=/mnt/local \
  -e HF_HUB_CACHE=/mnt/local/hf \
  -e HUGGINGFACE_HUB_CACHE=/mnt/local/hf \
  vllm/vllm-openai:nightly \
  Qwen/Qwen3.5-9B \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --language-model-only \
  --max-model-len 8192 \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 \
  --max-cudagraph-capture-size 32
```

The first `docker run` of this checkpoint pulls the weights into `/mnt/local/hf`. `curl -sS http://127.0.0.1:8000/health` returns 200 when the API is up.

```bash
sudo docker exec vllm-qwen35-9b vllm bench serve \
  --backend openai-chat \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/chat/completions \
  --model Qwen/Qwen3.5-9B \
  --dataset-name random \
  --num-prompts 20 \
  --random-input-len 256 \
  --random-output-len 128 \
  --max-concurrency 4
```

The same command was repeated with `--max-concurrency` set to 4, 8, 32, and 64.

## What data was collected

Each saved run sent 20 synthetic requests of 256 input tokens and 128 output tokens. All 20 succeeded and none failed. Token counts were the same every time: **5,329** input tokens (the chat template adds a few on top of 256) and **2,560** generated tokens.

The concurrency-1 table scrolled out of the terminal log and was not saved. The command above did not pass `enable_thinking`.

| | Concurrency 4 | Concurrency 8 | 20 in flight (cap 32) | 20 in flight (cap 64) |
| --- | ---: | ---: | ---: | ---: |
| Duration | 44.54 s | 27.84 s | 11.92 s | 11.90 s |
| Requests per second | 0.45 | 0.72 | 1.68 | 1.68 |
| Output tok/s | 57.48 | 91.94 | 214.70 | 215.15 |
| Peak output tok/s | 60 | 120 | 260 | 260 |
| Total tok/s | 177.14 | 283.33 | 661.64 | 663.00 |
| Mean TTFT | 327 ms | 551 ms | 1,060 ms | 1,034 ms |
| Median TTFT | 372 ms | 661 ms | | |
| P99 TTFT | 385 ms | 672 ms | 1,590 ms | 1,565 ms |
| Mean time per output token | 67.53 ms | 69.28 ms | 84.87 ms | 84.87 ms |
| P99 time per output token | 68.73 ms | 72.94 ms | | |
| One reply | 14.8 tok/s | 14.4 tok/s | 11.8 tok/s | 11.8 tok/s |

The last two columns are the same measurement. Only 20 prompts were sent, so a cap of 32 and a cap of 64 both kept all 20 in flight. The server flag `--max-num-seqs 32` would also queue anything past 32.

## What performance conclusions can be drawn

Batching raises GPU throughput and costs each user a little latency.

- From 4 to 8 concurrent requests, output throughput rose from **57.5 to 91.9 tok/s** and the same 20 requests finished in **28 s** instead of **45 s**. One reply stayed near **15 tok/s**. Mean time to first token rose from **327 ms to 551 ms**.
- With all 20 requests in flight, the batch finished in about **12 s** at about **215 output tok/s**. Each reply slowed to **11.8 tok/s**, and mean time to first token grew to about **1.0–1.6 s**. Decode itself only moved from about 68 ms per token to 85 ms.
- Concurrency 4 is the better of the measured points for one person watching a reply. Higher concurrency is the better point when several requests share the GPU.
- The L4 is memory-bandwidth bound on this model. Extra concurrency fills the card. It does not make a single answer faster.

