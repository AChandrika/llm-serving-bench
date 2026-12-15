"""Turn the result files into a table, a chart, a quality check and a resume line.

  python report.py results/hf.json results/vllm_fp16.json results/vllm_awq.json
"""

import difflib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(paths):
    return [json.load(open(p)) for p in paths]


def best(r):
    return max(r["runs"], key=lambda x: x["output_tok_per_s"])


def main(paths):
    res = load(paths)
    label = lambda r: r.get("label") or r["runs"][0]["config"]

    print(f"\nDevice: {res[0]['device']}   output length: {res[0]['max_new_tokens']} tokens per request\n")
    print(f"{'config':<18}{'batch':>7}{'tok/s':>10}{'seconds':>10}")
    for r in res:
        for run in r["runs"]:
            print(f"{label(r):<18}{run['batch']:>7}{run['output_tok_per_s']:>10.0f}{run['seconds']:>10.2f}")
    print(f"\n{'config':<18}{'best tok/s':>11}{'p50 latency':>13}{'p95 latency':>13}{'load s':>8}")
    for r in res:
        b = best(r)
        print(f"{label(r):<18}{b['output_tok_per_s']:>11.0f}{r['latency_p50_s']:>12.2f}s{r['latency_p95_s']:>12.2f}s{r['load_s']:>8.1f}")
    hf = next((r for r in res if r["engine"] == "hf"), None)
    if hf and hf.get("peak_mem_gb"):
        print(f"\nHF peak GPU memory: {hf['peak_mem_gb']} GB (vLLM reserves a fixed share up front, so its number isn't comparable)")

    # quality: do the engines give the same greedy answers?
    base = next((r for r in res if r.get("quantization") is None and r["engine"] == "vllm"), hf)
    print("\nAnswer agreement with", label(base), "(greedy decoding, natural stopping):")
    for r in res:
        if r is base:
            continue
        pairs = list(zip(base["quality_outputs"], r["quality_outputs"]))
        exact = sum(a.strip() == b.strip() for a, b in pairs) / len(pairs)
        sim = sum(difflib.SequenceMatcher(None, a, b).ratio() for a, b in pairs) / len(pairs)
        print(f"  {label(r):<18} identical {exact:5.0%}   average text similarity {sim:5.0%}")

    # chart: throughput against batch size
    fig, ax = plt.subplots(figsize=(7, 4))
    for r in res:
        xs = [x["batch"] for x in r["runs"]]
        ys = [x["output_tok_per_s"] for x in r["runs"]]
        ax.plot(xs, ys, marker="o", label=label(r))
    ax.set_xscale("log", base=2)
    ax.set_xlabel("requests sent together (batch size)")
    ax.set_ylabel("output tokens per second")
    ax.set_title(f"Qwen2.5-0.5B serving throughput on {res[0]['device']}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/throughput.png", dpi=150)
    print("\nchart saved to results/throughput.png")

    if hf:
        v = next((r for r in res if r["engine"] == "vllm" and r.get("quantization") is None), None)
        if v:
            hb, vb = best(hf), best(v)
            print("\nResume line draft (check every number before using it):")
            print(f"  Benchmarked Qwen2.5-0.5B serving on a {res[0]['device']}: vLLM reached {vb['output_tok_per_s']:.0f} output "
                  f"tokens/s vs {hb['output_tok_per_s']:.0f} for batched Hugging Face generate "
                  f"({vb['output_tok_per_s'] / hb['output_tok_per_s']:.1f}x), and measured latency and quality trade-offs of AWQ 4-bit.")


if __name__ == "__main__":
    main(sys.argv[1:])
