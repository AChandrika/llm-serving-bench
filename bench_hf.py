"""Baseline: plain Hugging Face transformers generate().

  python bench_hf.py --model Qwen/Qwen2.5-0.5B-Instruct --out results/hf.json

Throughput runs force every request to produce exactly --max-new-tokens tokens (min_new_tokens),
so both engines do the same amount of work. The quality run lets the model stop naturally.
"""

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_common import chat, make_prompts, pct, save


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--n", type=int, default=256, help="prompts per throughput run")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--batch-sizes", default="1,8,32,64")
    p.add_argument("--latency-requests", type=int, default=32)
    p.add_argument("--out", default="results/hf.json")
    a = p.parse_args()

    cuda = torch.cuda.is_available()
    dev = "cuda" if cuda else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if cuda else torch.float32).to(dev).eval()
    load_s = time.time() - t0
    prompts = chat(tok, make_prompts(a.n))

    def generate(batch, fixed=True):
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        # Override the model's shipped defaults (Qwen sets repetition_penalty=1.05, which HF applies even when greedy)
        # so HF decodes exactly like vLLM's SamplingParams(temperature=0).
        kw = dict(max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                  repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
        if fixed:
            kw["min_new_tokens"] = a.max_new_tokens
        with torch.no_grad():
            out = model.generate(**enc, **kw)
        if cuda:
            torch.cuda.synchronize()
        return out[:, enc["input_ids"].shape[1]:]

    generate(prompts[:2])                                   # warm-up: first call pays one-time costs
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    runs = []
    for bs in [int(x) for x in a.batch_sizes.split(",")]:
        n = a.latency_requests if bs == 1 else a.n          # batch size 1 is slow; a smaller sample is enough
        t0 = time.time()
        for i in range(0, n, bs):
            generate(prompts[i:i + bs])
        dt = time.time() - t0
        toks = n * a.max_new_tokens
        runs.append({"engine": "hf", "config": "HF fp16" if cuda else "HF fp32 (cpu)", "batch": bs, "requests": n,
                     "seconds": round(dt, 3), "output_tok_per_s": round(toks / dt, 1)})
        print(runs[-1], flush=True)

    lat = []
    for i in range(a.latency_requests):                     # one request at a time: what a single user waits
        t0 = time.time()
        generate(prompts[i:i + 1])
        lat.append(time.time() - t0)

    quality = []
    for i in range(0, a.latency_requests, 8):               # natural stopping, for comparing answers later
        out = generate(prompts[i:i + 8], fixed=False)
        quality += tok.batch_decode(out, skip_special_tokens=True)

    save(a.out, {"engine": "hf", "model": a.model, "device": torch.cuda.get_device_name(0) if cuda else "cpu",
                 "load_s": round(load_s, 1), "max_new_tokens": a.max_new_tokens, "runs": runs,
                 "latency_p50_s": round(pct(lat, .5), 3), "latency_p95_s": round(pct(lat, .95), 3),
                 "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
                 "quality_outputs": quality})
    print("saved", a.out)


if __name__ == "__main__":
    main()
