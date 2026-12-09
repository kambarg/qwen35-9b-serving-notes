# Qwen3.5-9B on NVIDIA A10G

`vllm bench serve` sweep of the `RedHatAI/Qwen3.5-9B-quantized.w4a16` checkpoint on a single A10G. Detailed per-request latencies were saved so the five concurrency points can be plotted as a Pareto.

## Overview

The GPU is one **NVIDIA A10G**, 23,028 MiB, compute capability 8.6. It is Ampere, 300 W, PCIe x16, with an SM clock up to 1,710 MHz and a memory clock up to 6,251 MHz. Compute capability 8.6 has no FP8 tensor cores, so an FP8 checkpoint was not used.

The server was `vllm/vllm-openai:nightly` in container `vllm-qwen35-9b-w4a16`. It served `RedHatAI/Qwen3.5-9B-quantized.w4a16` as `Qwen/Qwen3.5-9B`, text only (`--language-model-only`), with `--reasoning-parser qwen3`, `--enable-prompt-tokens-details`, `--max-model-len 262144`, and `--gpu-memory-utilization 0.90`.

W4A16 packs linear-layer weights as symmetric int4, group size 128, compressed-tensors (`pack-quantized`), computed with Marlin. Embeddings, `lm_head`, Gated DeltaNet `linear_attn` layers, and the vision encoder stay BF16. The KV cache is not quantized. Weights used **9.41 GiB** and left about **10 GiB** for the KV cache, on the order of **298,000** tokens. That cache holds 32 sequences of the bench prompts (1,024 in / 128 out). A single 262,144-token request still fits about one at a time.

A full BF16 `Qwen/Qwen3.5-9B` load was tried after the W4A16 container was removed. The weights occupied **16.7 GiB** and left **3.8 GiB** for the KV cache. A 262,144-token context needed **8.2 GiB**, so the engine stopped. vLLM’s free-memory estimate for that card was about **117,504** tokens. No BF16 benchmark was collected.

Two server settings define the Pareto run:

- Concurrent sequences were set to **32** (`--max-num-seqs 32`), so 32 requests can decode together.
- CUDA graphs were captured up to that batch size (`--max-cudagraph-capture-size 32`), so those batch sizes run from captured graphs.

Thinking was off (`enable_thinking: false`). The sweep shows total throughput against per-user interactivity as concurrency goes from 2 to 32.

## How to run

These commands ran on the A10G host. The chart uses the five fixed-length runs at concurrency 2, 4, 8, 16, and 32.

```bash
sudo docker pull vllm/vllm-openai:nightly

sudo docker rm -f vllm-qwen35-9b-w4a16
sudo docker run -d --name vllm-qwen35-9b-w4a16 \
  --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -v /mnt/local:/mnt/local \
  -e HF_HOME=/mnt/local/hf \
  -e HF_HUB_CACHE=/mnt/local/hf \
  -e HUGGINGFACE_HUB_CACHE=/mnt/local/hf \
  vllm/vllm-openai:nightly \
  RedHatAI/Qwen3.5-9B-quantized.w4a16 \
  --served-model-name Qwen/Qwen3.5-9B \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --language-model-only \
  --enable-prompt-tokens-details \
  --max-model-len 262144 \
  --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 \
  --max-cudagraph-capture-size 32
```

There was no separate Hugging Face download. The first `docker run` pulls the checkpoint into `/mnt/local/hf`. This image has no separate `vllm-bench` binary. The client is `vllm bench serve` inside the container. The log line `Application startup complete` means the API is up (`sudo docker logs -f vllm-qwen35-9b-w4a16`).

```bash
mkdir -p /mnt/local/bench-results

sudo docker exec vllm-qwen35-9b-w4a16 \
  vllm bench serve \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --host 127.0.0.1 \
  --port 8000 \
  --model Qwen/Qwen3.5-9B \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 128 \
  --random-range-ratio 0 \
  --ignore-eos \
  --temperature 0 \
  --num-warmups 5 \
  --num-prompts 100 \
  --request-rate inf \
  --max-concurrency 2 \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,90,99 \
  --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' \
  --save-result \
  --save-detailed \
  --result-dir /mnt/local/bench-results \
  --result-filename qwen35-c2-fixed.json
```

The same command was repeated with `--max-concurrency` set to 4, 8, 16, and 32. Only that flag changed between points. `--save-result` and `--save-detailed` write the summary and the per-request series used for the chart.

## What data was collected

Each Pareto point sent 100 synthetic requests of 1,024 input tokens and 128 output tokens. Five warmup requests ran first and were excluded. All 100 measured requests succeeded at every concurrency. The client kept `--max-concurrency` requests in flight (`--request-rate inf`) and did not vary prompt length (`--random-range-ratio 0`).

| Flag | Value | What it records |
| --- | --- | --- |
| `--backend openai-chat`, `--endpoint /v1/chat/completions` | chat API | Requests go through the chat template, the same path as a real client. |
| `--dataset-name random` | synthetic tokens | Prompt text is random tokens, so the score is serving speed. |
| `--random-input-len` / `--random-output-len` | 1024 / 128 | Every request has the same shape. The curve moves because of concurrency. |
| `--ignore-eos` | on | The model runs all 128 output tokens. |
| `--temperature` | 0 | Greedy decoding, so sampling does not add latency noise. |
| `--percentile-metrics` | `ttft,tpot,itl,e2el` | Time to first token, time per later output token, gap between tokens, and full request time. |
| `--metric-percentiles` | 50, 90, 99 | Median, 90th, and 99th quantile of those series. |
| `enable_thinking: false` | in `--extra-body` | Turns off Qwen3.5 reasoning, so the 128 output tokens are the reply. |

The plot:

![Total throughput vs p90 interactivity. Concurrency 2 is 804 tok/s at 53.0 tok/s/user. Concurrency 32 is 2,960 tok/s at 2.5 tok/s/user.](vllm-bench-chart.png)

The horizontal axis is p90 interactivity, `1000 / p90 inter-token latency (ms)`, in tokens per second per user. The vertical axis is total throughput: prompt tokens plus generated tokens, divided by the wall-clock duration of the run.

| Concurrency | Total throughput | p90 interactivity |
| ---: | ---: | ---: |
| 2 | 804 tok/s | 53.0 tok/s/user |
| 4 | 1,333 tok/s | 51.1 tok/s/user |
| 8 | 1,959 tok/s | 47.6 tok/s/user |
| 16 | 2,541 tok/s | 41.0 tok/s/user |
| 32 | 2,960 tok/s | 2.5 tok/s/user |

`--save-detailed` keeps every inter-token gap. Each request records 127 gaps after the first token, so 100 requests produce 12,700 gaps. A normal gap is one decode step: the GPU reads the weights and the KV cache and emits the next token for every request already running.

At concurrency 16 that step is about 24 ms. The median through the 90th percentile all sit on it: 23.5 ms, 24.0 ms, 24.2 ms, and 24.6 ms. The mean is 45 ms because a few long pauses pull it up. The client sends all 100 requests at once, and the server runs 16, so 84 are admitted later. Each admission prefills a 1,024-token prompt in the same step that writes the next token for the requests already decoding, and those requests record the whole pause as one gap. That is 84 × 16 = 1,344 long gaps, about 11% of 12,700. Nine gaps in ten are still the 24 ms step, so the 90th percentile stays there. The pauses show up at the 99th percentile, 405 ms.

At concurrency 32 the decode step itself slows to about 30 ms. The 80th percentile of the gap is 30.4 ms and the 85th is 31.6 ms. Throughput in that comparison rises from 2,539 to 2,958 tok/s. The 90th percentile jumps to 393 ms because more of the gaps are admission pauses. The first 32 requests start together. The other 68 are admitted later, and each pause is written onto the 32 running replies: 68 × 32 = 2,176 long gaps, 17% of 12,700. About 83% of the gaps are the normal step, so the 90th percentile falls inside the pauses.

The server log shows those pauses are a prompt being loaded, while the KV cache is still partly free.

## What performance conclusions can be drawn

Raising concurrency fills the A10G and trades per-user token rate for total throughput. The detailed gaps show where that trade stops being smooth.

- From concurrency 2 to 16, total throughput rose from **804 to 2,541 tok/s** while p90 interactivity fell from **53.0 to 41.0 tok/s/user**. Decode at concurrency 16 is still about a **24 ms** step. Concurrency 16 is the last measured point that keeps a reply near 40 tok/s/user.
- At concurrency 32, total throughput reached **2,960 tok/s** and p90 inter-token latency jumped from about **24 ms to 392 ms**, so p90 interactivity fell to **2.5 tok/s/user**. The decode step itself only slowed to about **30 ms** (80th percentile 30.4 ms, 85th 31.6 ms). Most gaps stayed near that step, and throughput still rose, from 2,539 to 2,958 tok/s.
- The p90 cliff is admission of the remaining prompts. Sixty-eight later requests each stall the 32 running replies for a full 1,024-token prefill, which is 2,176 long gaps, 17% of 12,700. That share is large enough to land inside the 90th percentile. At concurrency 16 the same kind of pause is only about 11% of the gaps, so it shows up at the 99th percentile (405 ms) and the 90th stays on the 24 ms step.
- The KV cache was **41.9%** full (of 297,660 tokens) while those pauses happened, and prompt throughput in that 10-second window was **2,695 tok/s** beside **391** generated tok/s. The slowdown is a prompt load sharing a step with decode. Total throughput still rose, and most gaps stayed near 30 ms, with cache left over.
- Splitting each new prompt across steps removes the single ~393 ms gap. The server flag `--max-num-batched-tokens` caps how many prompt tokens are allowed in one step. Each step then reads a small piece of the new prompt and still writes one token for the requests already running, so those gaps grow a little past 30 ms.
