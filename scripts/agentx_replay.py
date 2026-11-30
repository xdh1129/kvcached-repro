"""Replay an AgentX plan (scripts/agentx_plan.py) against the swap proxy.

Instances (<run_dir>/instances.tsv, from run_agent_rr.sh with COPIES=1) are g<gpu>_a1/a2/a3 =
the L / M / S model of that GPU. Every request goes to the instance of its target on its
lane's GPU. Each lane runs its sessions one after another (closed loop, like AgentX's
agent clients); inside a session a request is sent once all of its dependencies finished
and their delays passed (see agentx_plan.py). GPUs are not synchronized.

New lanes stop starting requests --duration seconds after the workload start; requests
already sent are awaited (--request-timeout bounds each one).

--schedule <reference requests.jsonl>: replay exactly the requests that reference run sent,
each to the GPU it went to there, with no deadline (requests the reference did not send are
skipped and count as finished at once; the reference sent a request only after its
dependencies, so the set is closed under them). Runs of different paths then serve the same
requests with the same placement and differ only in the data path.

Prompts: each plan block becomes 64 synthetic token ids drawn from a generator seeded by
(session, block id), so prefixes shared in the trace are shared token-for-token.

Writes <run_dir>/requests.jsonl, one line per request:
  id ("<gpu>:<lane>:<session#>:<request#>", also sent as X-Request-Id), gpu, lane, session,
  session_idx, req_idx, stream, target, instance, trace_model, first_of_session, prompt_len,
  max_tokens, ready_t (all deps satisfied), sent_t, first_token_t, done_t (unix),
  output_tokens, ok, error
usage: python agentx_replay.py <run_dir> --proxy URL --plan plan.json [--duration 1200]
"""

import argparse
import asyncio
import json
import os
import re
import time

import aiohttp
import numpy as np

TARGET_INDEX = {"L": 1, "M": 2, "S": 3}
BLOCK_TOKENS = 64


class Tokens:
    def __init__(self, session_key):
        self.key = session_key
        self.cache = {}

    def block(self, b):
        t = self.cache.get(b)
        if t is None:
            t = np.random.default_rng([self.key, b]).integers(1000, 30000, BLOCK_TOKENS).tolist()
            self.cache[b] = t
        return t

    def prompt(self, blocks):
        out = []
        for b in blocks:
            out += self.block(b)
        return out


async def send(http, args, rec, body):
    out_n = 0
    try:
        rec["sent_t"] = time.time()
        async with http.post(f"{args.proxy}/{rec['instance']}/v1/completions", json=body,
                             headers={"X-Request-Id": rec["id"]}) as resp:
            if resp.status != 200:
                rec["error"] = f"HTTP {resp.status}: {(await resp.text())[:300]}"
                return
            async for raw in resp.content:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[5:])
                if chunk.get("choices") and rec["first_token_t"] is None:
                    rec["first_token_t"] = time.time()
                if chunk.get("usage"):
                    out_n = chunk["usage"].get("completion_tokens") or 0
            rec["done_t"] = time.time()
            rec["output_tokens"] = out_n
            rec["ok"] = out_n == body["max_tokens"]
            if not rec["ok"]:
                rec["error"] = f"got {out_n} output tokens"
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"


async def choose_gpu(http, args, idx):
    """least-loaded: see below. Model affinity: the GPU where the target model is awake (fewest requests in flight on
    that GPU if both are); if it is awake nowhere, the GPU with the fewest requests in flight
    (then the most free memory)."""
    async with http.get(f"{args.proxy}/state") as r:
        st = await r.json()
    inst, free = st["instances"], st["free_mib"]
    load = {}
    for v in inst.values():
        load[v["gpu"]] = load.get(v["gpu"], 0) + v["inflight"]
    gpus = sorted(args.gpus)
    awake = [g for g in gpus if inst.get(f"g{g}_a{idx}", {}).get("awake")]
    if args.router == "least-loaded":
        # fewest requests at the proxy (running, queued or waiting for a swap) on the GPU,
        # whatever is awake there; ties go to the GPU where the target is awake, then the
        # one with the most free memory
        g = min(gpus, key=lambda x: (load.get(x, 0), x not in awake, -free.get(str(x), 0)))
        return g, "awake" if g in awake else "cold"
    if awake:
        g = min(awake, key=lambda x: (load.get(x, 0), -free.get(str(x), 0)))
        return g, "awake"
    g = min(gpus, key=lambda x: (load.get(x, 0), -free.get(str(x), 0)))
    return g, "cold"


async def run_session(http, args, g, lane, si, sess, out, deadline):
    reqs = sess["requests"]
    tok = Tokens(int(sess["session"][:15], 16))  # session ids are hex
    done = [asyncio.Event() for _ in reqs]
    done_t = [None] * len(reqs)
    t_start = time.monotonic()
    first_seen = set()

    async def one(i, r):
        rid = f"{g}:{lane}:{si}:{i}"
        if args.schedule is not None and rid not in args.schedule:  # skip at once, no release wait
            done_t[i] = time.monotonic()
            done[i].set()
            return
        if r["deps"]:
            for j, _ in r["deps"]:
                await done[j].wait()
            ready = max(done_t[j] + d for j, d in r["deps"])
        else:
            ready = t_start + r["release_s"]
        now = time.monotonic()
        if ready > now:
            await asyncio.sleep(ready - now)
        if time.monotonic() >= deadline:
            done_t[i] = time.monotonic()
            done[i].set()
            return
        idx = TARGET_INDEX[r["target"]]
        route = None
        if args.schedule is not None:
            g_req, route = args.schedule[rid], "schedule"
        elif args.router != "static":
            g_req, route = await choose_gpu(http, args, idx)
        else:
            g_req = g
        inst = f"g{g_req}_a{idx}"
        first = inst not in first_seen
        first_seen.add(inst)
        prompt = tok.prompt(r["blocks"])
        rec = {"id": rid, "gpu": g_req, "lane_gpu": g, "route": route, "lane": lane, "session": sess["session"],
               "session_idx": si, "req_idx": i, "stream": r["stream"], "target": r["target"],
               "instance": inst, "trace_model": r["model"], "first_of_session": first,
               "prompt_len": len(prompt), "max_tokens": r["out"], "ready_t": time.time(),
               "sent_t": None, "first_token_t": None, "done_t": None, "output_tokens": 0,
               "ok": False, "error": None}
        body = {"model": args.models[inst], "prompt": prompt, "max_tokens": r["out"],
                "min_tokens": r["out"], "ignore_eos": True, "temperature": 0.0, "stream": True,
                "stream_options": {"include_usage": True}}
        await send(http, args, rec, body)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        done_t[i] = time.monotonic()
        done[i].set()

    await asyncio.gather(*(one(i, r) for i, r in enumerate(reqs)))


async def run_lane(http, args, g, lane, sessions, out, deadline):
    for si, sess in enumerate(sessions):
        if time.monotonic() >= deadline:
            return
        await run_session(http, args, g, lane, si, sess, out, deadline)
    print(f"g{g} lane {lane}: ran out of sessions before the deadline", flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--proxy", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--duration", type=float, default=1200)
    ap.add_argument("--request-timeout", type=float, default=900)
    ap.add_argument("--schedule", help="reference run's requests.jsonl: send its requests to its GPUs, no deadline")
    ap.add_argument("--router", choices=["static", "model-affinity", "least-loaded"], default="static",
                    help="static: a lane's requests go to its own GPU; model-affinity: the GPU where the "
                         "target is awake; least-loaded: the GPU with the fewest requests in flight")
    args = ap.parse_args()

    args.models = {}
    gpus = set()
    for line in open(os.path.join(args.run_dir, "instances.tsv")).read().splitlines():
        name, repo, gpu, port = line.split("\t")
        if not re.fullmatch(r"g\d+_a[123]", name):
            raise ValueError(f"unexpected instance name {name}")
        args.models[name] = repo
        gpus.add(gpu)
    args.gpus = [int(x) for x in gpus]
    args.schedule_file = os.path.abspath(args.schedule) if args.schedule else None
    if args.schedule:
        sched = [json.loads(x) for x in open(args.schedule)]
        args.schedule = {x["id"]: x["gpu"] for x in sched}
        args.duration = float("inf")
        print(f"schedule: {len(args.schedule)} requests from {args.schedule_file}", flush=True)
    plan = json.load(open(args.plan))
    lanes = [(int(g), li, sess) for g, ls in plan["gpus"].items() if g in gpus for li, sess in enumerate(ls)]
    print(f"{len(lanes)} lanes on GPUs {sorted(gpus)}, duration {args.duration} s", flush=True)

    http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=args.request_timeout),
                                 connector=aiohttp.TCPConnector(limit=0, force_close=True))
    with open(os.path.join(args.run_dir, "requests.jsonl"), "w") as out, \
            open(os.path.join(args.run_dir, "config.txt"), "a") as cfg:
        cfg.write(f"agentx_plan={os.path.abspath(args.plan)}\nagentx_duration_s={args.duration}\n"
                  f"agentx_router={'schedule' if args.schedule is not None else args.router}\n"
                  f"agentx_schedule={args.schedule_file or ''}\n")
        cfg.write(f"workload_start={time.time():.3f}\n")
        cfg.flush()
        deadline = time.monotonic() + args.duration  # inf with --schedule
        await asyncio.gather(*(run_lane(http, args, g, li, sess, out, deadline) for g, li, sess in lanes))
        cfg.write(f"workload_end={time.time():.3f}\n")
    await http.close()


if __name__ == "__main__":
    asyncio.run(main())
