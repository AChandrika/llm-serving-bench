"""vLLM offline engine, same prompts and same output lengths as bench_hf.py.

  python bench_vllm.py --model Qwen/Qwen2.5-0.5B-Instruct --label "vLLM fp16" --out results/vllm_fp16.json
  python bench_vllm.py --model Qwen/Qwen2.5-0.5B-Instruct-AWQ --quantization awq --label "vLLM AWQ 4-bit" --out results/vllm_awq.json

Run each configuration in its own process: vLLM reserves most of the GPU's memory up front,
so two engines in one process don't fit, and a fresh process gives a clean measurement.
"""

import argparse
import time

from bench_common import make_prompts, pct, save


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--quantization", default=None)
    p.add_argument("--label", default="vLLM fp16")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--batch-sizes", default="1,8,32,64,256")
    p.add_argument("--latency-requests", type=int, default=32)
    p.add_argument("--gpu-mem", type=float, default=0.85, help="share of GPU memory vLLM may reserve")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(model=a.model, quantization=a.quantization, dtype="half", max_model_len=2048,
              gpu_memory_utilization=a.gpu_mem, seed=0)
    load_s = time.time() - t0
    tok = llm.get_tokenizer()
    msgs = make_prompts(a.n)
    prompts = [tok.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True)
               for m in msgs]

    fixed = SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens, ignore_eos=True)   # same work as HF
    natural = SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens)

    llm.generate(prompts[:2], fixed, use_tqdm=False)                                        # warm-up

    runs = []
    for bs in [int(x) for x in a.batch_sizes.split(",")]:
        n = a.latency_requests if bs == 1 else a.n
        t0 = time.time()
        for i in range(0, n, bs):
            llm.generate(prompts[i:i + bs], fixed, use_tqdm=False)
        dt = time.time() - t0
        runs.append({"engine": "vllm", "config": a.label, "batch": bs, "requests": n,
                     "seconds": round(dt, 3), "output_tok_per_s": round(n * a.max_new_tokens / dt, 1)})
        print(runs[-1], flush=True)

    lat = []
    for i in range(a.latency_requests):
        t0 = time.time()
        llm.generate(prompts[i:i + 1], fixed, use_tqdm=False)
        lat.append(time.time() - t0)

    outs = llm.generate(prompts[:a.latency_requests], natural, use_tqdm=False)
    quality = [o.outputs[0].text for o in outs]

    import torch
    save(a.out, {"engine": "vllm", "model": a.model, "label": a.label, "quantization": a.quantization,
                 "device": torch.cuda.get_device_name(0), "load_s": round(load_s, 1), "max_new_tokens": a.max_new_tokens,
                 "runs": runs, "latency_p50_s": round(pct(lat, .5), 3), "latency_p95_s": round(pct(lat, .95), 3),
                 "quality_outputs": quality})
    print("saved", a.out)


if __name__ == "__main__":
    main()
