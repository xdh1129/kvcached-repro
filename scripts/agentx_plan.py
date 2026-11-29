"""Build a replay plan for scripts/agentx_replay.py from an AgentX WEKA trace corpus.

Each GPU gets LANES client lanes (AgentX "concurrent agent clients"). A lane replays
sessions one after another, taken in order from a seeded shuffle of the corpus (GPUs
get disjoint sessions). Each session starts at a seeded point between 25% and 75% of
its duration, as AgentX does; requests before that point are dropped.

Per request the plan keeps:
  stream     "main" or the subagent id
  target     L / M / S from the trace's model field: opus|fable -> L, sonnet -> M, haiku -> S
  blocks     the trace's chained 64-token hash ids, every 2nd one kept (token scale 0.5;
             each kept block becomes BLOCK_TOKENS=64 synthetic tokens, so a request's prompt
             is about half its trace input and shared prefixes stay shared)
  out        output tokens, scaled 0.5 (>= 1), clipped so prompt + out <= max_len
  deps       [[request index, delay_s], ...]: the request is sent once every dependency
             finished and its delay passed. delay = trace gap after that request's end,
             clipped to [0, GAP_CAP]. Dependencies: previous request of the same stream;
             a stream's first request depends on the latest request of another stream that
             ended before it (the spawning turn); a main-agent request also depends on the
             last request of each subagent group that ended since the previous main request.
             Requests with no dependency in the window are released min(t - start, GAP_CAP)
             after the session starts.
usage: python agentx_plan.py <traces.jsonl> <plan.json> [--gpus 6 7] [--lanes 6]
                             [--sessions-per-lane 12] [--gap-cap 60] [--max-len 131072] [--seed 0]
"""

import argparse
import json
import random

TARGET = {"opus": "L", "fable": "L", "sonnet": "M", "haiku": "S"}


def target(model):
    for k, v in TARGET.items():
        if f"claude-{k}" in model:
            return v
    raise ValueError(f"unknown model {model}")


def flatten(sess):
    out = []
    for r in sess["requests"]:
        if r.get("type") == "subagent":
            for c in r["requests"]:
                out.append((r["agent_id"], c))
        else:
            out.append(("main", r))
    out.sort(key=lambda x: x[1]["t"])
    return out


def role_target(stream, r, short_in):
    """--routing role: haiku calls and short calls (original input <= short_in) -> S,
    other subagent calls -> M, other main-agent calls -> L."""
    if "claude-haiku" in r["model"] or r["in"] <= short_in:
        return "S"
    return "L" if stream == "main" else "M"


def plan_session(sess, rng, gap_cap, max_len, scale_keep=2, routing="model", short_in=16384):
    reqs = flatten(sess)
    t0 = min(r["t"] for _, r in reqs)
    t1 = max(r["t"] + r["api_time"] for _, r in reqs)
    start = t0 + rng.uniform(0.25, 0.75) * (t1 - t0)
    reqs = [(s, r) for s, r in reqs if r["t"] >= start]
    plan = []
    last_in_stream = {}
    last_main = None
    for i, (s, r) in enumerate(reqs):
        end = lambda j: reqs[j][1]["t"] + reqs[j][1]["api_time"]
        gap = lambda j: min(max(r["t"] - end(j), 0.0), gap_cap)
        deps = {}
        if s in last_in_stream:
            j = last_in_stream[s]
            deps[j] = gap(j)
        else:
            cands = [j for j in range(i) if reqs[j][0] != s and end(j) <= r["t"]]
            if cands:
                j = max(cands, key=end)
                deps[j] = gap(j)
        if s == "main" and last_main is not None:
            since = reqs[last_main][1]["t"]
            last_of_group = {}
            for j in range(i):
                if reqs[j][0] != "main":
                    last_of_group[reqs[j][0]] = j
            for j in last_of_group.values():
                if since < end(j) <= r["t"]:
                    deps[j] = gap(j)
        blocks = r["hash_ids"][::scale_keep]
        out = max(1, r["out"] // scale_keep)
        tgt = target(r["model"]) if routing == "model" else role_target(s, r, short_in)
        max_blocks = (max_len - out) // 64
        blocks = blocks[:max_blocks]
        plan.append({"stream": s, "target": tgt, "model": r["model"],
                     "trace_t": round(r["t"] - start, 3), "trace_in": r["in"], "trace_out": r["out"],
                     "blocks": blocks, "out": out,
                     "release_s": None if deps else round(min(r["t"] - start, gap_cap), 3),
                     "deps": [[j, round(d, 3)] for j, d in sorted(deps.items())]})
        last_in_stream[s] = i
        if s == "main":
            last_main = i
    return {"session": sess["id"], "start_frac": round((start - t0) / max(t1 - t0, 1e-9), 3), "requests": plan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("out")
    ap.add_argument("--gpus", type=int, nargs="+", default=[6, 7])
    ap.add_argument("--lanes", type=int, default=6)
    ap.add_argument("--sessions-per-lane", type=int, default=12)
    ap.add_argument("--gap-cap", type=float, default=60.0)
    ap.add_argument("--max-len", type=int, default=131072)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--token-keep", type=int, default=2,
                    help="keep every n-th hash block (token scale 1/n; each kept block = 64 tokens)")
    ap.add_argument("--routing", choices=["model", "role"], default="model",
                    help="model: trace model field; role: main -> L, subagent -> M, haiku/short -> S")
    ap.add_argument("--short-in", type=int, default=16384,
                    help="role routing: original input tokens at or below which a call goes to S")
    args = ap.parse_args()

    sessions = [json.loads(l) for l in open(args.traces)]
    rng = random.Random(args.seed)
    order = list(range(len(sessions)))
    rng.shuffle(order)
    need = len(args.gpus) * args.lanes * args.sessions_per_lane
    if need > len(order):
        raise SystemExit(f"need {need} sessions, corpus has {len(order)}")
    plan = {"gap_cap_s": args.gap_cap, "token_scale": 1 / args.token_keep, "block_tokens": 64,
            "max_len": args.max_len, "routing": args.routing, "short_in": args.short_in,
            "seed": args.seed, "traces": args.traces, "gpus": {}}
    k = 0
    for g in args.gpus:
        lanes = []
        for _ in range(args.lanes):
            lane = []
            for _ in range(args.sessions_per_lane):
                lane.append(plan_session(sessions[order[k]], rng, args.gap_cap, args.max_len,
                                         args.token_keep, args.routing, args.short_in))
                k += 1
            lanes.append(lane)
        plan["gpus"][str(g)] = lanes
    with open(args.out, "w") as f:
        json.dump(plan, f)
    n = sum(len(s["requests"]) for g in plan["gpus"].values() for l in g for s in l)
    print(f"{len(args.gpus)} GPUs x {args.lanes} lanes x {args.sessions_per_lane} sessions, {n} requests -> {args.out}")


if __name__ == "__main__":
    main()
