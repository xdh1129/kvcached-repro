"""LMCache (MP mode) + kvcached + tiered sleep compatibility check, against one running vLLM instance.

Steps (same prompt P of --tokens synthetic token ids, greedy, --out tokens):
  cold      first request: full prefill, stored to LMCache
  gpu_hit   repeat: vLLM's own prefix cache hits
  lmc_hit   after /reset_prefix_cache: only LMCache can supply the prefix
  wake_hit  after /sleep + /wake_up (TIERED_KV=recompute drops the GPU KV): LMCache again
Pass: every step returns the same token ids as cold; lmc_hit and wake_hit TTFT well below cold.
Writes <out>/check.json.
usage: python check_lmcache.py --port PORT --model REPO --out DIR [--tokens 16384] [--out-len 32]
"""
import argparse
import json
import os
import time

import numpy as np
import requests


METRICS = ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries",
           "vllm:external_prefix_cache_hits", "vllm:external_prefix_cache_queries")


def counters(base):
    out = dict.fromkeys(METRICS, 0.0)
    for line in requests.get(f"{base}/metrics", timeout=30).text.splitlines():
        for m in METRICS:
            if line.startswith(m + "_total"):
                out[m] += float(line.rsplit(" ", 1)[1])
    return out


def gen(base, model, prompt, n):
    c0 = counters(base)
    r = _gen(base, model, prompt, n)
    c1 = counters(base)
    r["gpu_hit_tokens"] = int(c1["vllm:prefix_cache_hits"] - c0["vllm:prefix_cache_hits"])
    r["lmcache_hit_tokens"] = int(c1["vllm:external_prefix_cache_hits"] - c0["vllm:external_prefix_cache_hits"])
    return r


def _gen(base, model, prompt, n):
    t0 = time.time()
    r = requests.post(f"{base}/v1/completions", stream=True, timeout=600, json={
        "model": model, "prompt": prompt, "max_tokens": n, "min_tokens": n, "ignore_eos": True,
        "temperature": 0.0, "stream": True, "return_token_ids": True, "return_tokens_as_token_ids": False})
    r.raise_for_status()
    ttft, ids = None, []
    for raw in r.iter_lines():
        line = raw.decode()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        for c in json.loads(line[5:]).get("choices") or []:
            if c.get("token_ids"):
                ttft = ttft or time.time() - t0
                ids += c["token_ids"]
    return {"ttft_s": round(ttft, 3), "total_s": round(time.time() - t0, 3), "ids": ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--out-len", type=int, default=32)
    ap.add_argument("--evict-tokens", type=int, default=0)
    a = ap.parse_args()
    base = f"http://localhost:{a.port}"
    prompt = np.random.default_rng(7).integers(1000, 30000, a.tokens).tolist()
    res = {}
    res["cold"] = gen(base, a.model, prompt, a.out_len)
    res["gpu_hit"] = gen(base, a.model, prompt, a.out_len)
    if a.evict_tokens:  # push P out of the offload CPU tier with another prompt, so P must come from storage
        other = np.random.default_rng(8).integers(1000, 30000, a.evict_tokens).tolist()
        res["evict"] = gen(base, a.model, other, 1)
    requests.post(f"{base}/reset_prefix_cache", timeout=60).raise_for_status()
    time.sleep(1)
    res["lmc_hit"] = gen(base, a.model, prompt, a.out_len)
    t = time.time()
    requests.post(f"{base}/sleep", params={"level": 1}, timeout=600).raise_for_status()
    sleep_s = time.time() - t
    t = time.time()
    requests.post(f"{base}/wake_up", timeout=600).raise_for_status()
    wake_s = time.time() - t
    res["wake_hit"] = gen(base, a.model, prompt, a.out_len)
    res.pop("evict", None)
    ref = res["cold"]["ids"]
    summary = {k: {"ttft_s": v["ttft_s"], "same_as_cold": v["ids"] == ref, "n": len(v["ids"]),
                  "gpu_hit_tokens": v["gpu_hit_tokens"], "lmcache_hit_tokens": v["lmcache_hit_tokens"],
                  "first_diff": next((i for i, (x, y) in enumerate(zip(v["ids"], ref)) if x != y), None),
                  "ids_head": v["ids"][:8]}
               for k, v in res.items()}
    summary["sleep_s"], summary["wake_s"] = round(sleep_s, 3), round(wake_s, 3)
    summary["pass"] = all(v["same_as_cold"] for k, v in summary.items() if isinstance(v, dict)) and \
        summary["lmc_hit"]["ttft_s"] < 0.5 * summary["cold"]["ttft_s"] and \
        summary["wake_hit"]["ttft_s"] < 0.5 * summary["cold"]["ttft_s"]
    os.makedirs(a.out, exist_ok=True)
    json.dump(summary, open(os.path.join(a.out, "check.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
