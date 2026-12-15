# llm-serving-bench

How much does a dedicated serving engine help a small model? This benchmark runs the same 256 prompts through
plain Hugging Face `generate()` and through vLLM, with and without 4-bit AWQ weights, on a single NVIDIA T4.

Every throughput run forces each request to produce exactly 128 tokens, so both engines do identical work.
A separate run lets the model stop naturally, to compare answers. Both engines decode greedily with the same settings.

## Results (Qwen2.5-0.5B-Instruct, Tesla T4, 128 output tokens per request)

| Config | Batch 1 | Batch 8 | Batch 32 | Batch 64 | Batch 256 | p50 latency | p95 latency |
|---|---|---|---|---|---|---|---|
| HF fp16 | 34 | 228 | 726 | 1,222 | – | 3.61 s | 4.30 s |
| vLLM fp16 | 155 | 935 | 2,490 | 3,347 | 4,809 | 0.81 s | 0.83 s |
| vLLM AWQ 4-bit | 233 | 1,231 | 3,113 | 3,808 | 4,684 | 0.53 s | 0.54 s |

Batch columns are output tokens per second. Latency is one request at a time.

![throughput](results/throughput.png)

## What I took from it

- **At the same batch size (64), vLLM gives 2.7x the throughput of Hugging Face**, and single-request latency drops from 3.61 s to 0.81 s.
  Continuous batching and the paged KV cache keep the GPU busy instead of padding every request to the longest one.
- **AWQ 4-bit is 1.5x faster for single requests but gives no gain at batch 256.** With few requests, each decoding step reads all
  the weights to produce a handful of tokens, so speed is limited by memory bandwidth, and 4-bit weights are a quarter of the bytes.
  With 256 requests, each weight read is shared across many tokens, so the arithmetic becomes the limit and dequantizing adds work.
- **vLLM takes longer to start** (103 s vs about 4 s for Hugging Face once the model is downloaded): it profiles memory and captures CUDA graphs up front, a good trade for a long-running server.
- **Same settings matter.** My first answer comparison showed HF and vLLM agreeing on only 16% of greedy answers. Qwen ships a default
  `repetition_penalty=1.05`, which Hugging Face applies even when greedy and vLLM doesn't. Overriding it raised agreement to 78%
  (94% average text similarity); the rest comes from small fp16 rounding differences between the engines' GPU kernels,
  which can flip a close choice between two tokens. AWQ 4-bit answers matched fp16 only 12% of the time.
- **Limits:** one small model, one GPU, synthetic prompts. "Identical answers" shows whether outputs differ, not which is better;
  judging AWQ's quality properly needs a scored task.

## Run it

Open `vllm_vs_hf_benchmark.ipynb` in Google Colab with a T4 GPU and run all cells (about 30–45 minutes), or:

```bash
pip install vllm
python bench_hf.py --out results/hf.json
python bench_vllm.py --model Qwen/Qwen2.5-0.5B-Instruct --label "vLLM fp16" --out results/vllm_fp16.json
python bench_vllm.py --model Qwen/Qwen2.5-0.5B-Instruct-AWQ --quantization awq --label "vLLM AWQ 4-bit" --out results/vllm_awq.json
python report.py results/hf.json results/vllm_fp16.json results/vllm_awq.json
```
