"""Report for AgentX round 2 (scripts/run_agentx2_suite.sh): TTFT and its parts, DRAM/SSD traffic,
cross-GPU contention, GPU stall.

Per run directory:
  requests.jsonl        client: sent_t, first_token_t, done_t, gpu (router's pick), target
  proxy_requests.jsonl  swap wait per request
  swaps.jsonl           sleeps / wakes (t_unix, duration_s) -> instance asleep intervals
  reqstats_<i>.jsonl    vLLM per request: queue_s, sched_to_first_s, decode_s, num_preemptions,
                        num_cached_tokens (request_id = "cmpl-<client id>...")
  kvxfer_<i>.jsonl      OffloadingConnector jobs: kind load/store, req_id, transfer_s, bytes, seen_done_t
  kvoff_<i>.jsonl       SSD-direct (Phoenix) jobs with exact t_start / t_end
  tiered_<i>.jsonl      sleep/wake data jobs (weights; KV is dropped on sleep in round 2)
  pcie_nvml.csv         NVML PCIe rx/tx MB/s per GPU (~24 ms; ~8% above payload)
  pcie.csv              10 ms block stats: nvme1n1/nvme2n1 read/write MB/s

1. TTFT (client: first token - sent) split into
     swap_wait  proxy wait for the model's wake (and the victim's sleep)
     frozen     time the instance was asleep after the request was admitted (sleep preempts it;
                it re-runs after the wake)
     queue      vLLM: first queued -> first scheduled
     load       offload load jobs of this request (transfer_s summed)
     prefill    the rest: TTFT - swap_wait - frozen - queue - load (>= 0)
   and decode (vLLM first -> last token).
2. Traffic: bytes per GPU (NVML rx/tx), NVMe read/write (both members), and app-level bytes:
   weights moved by wakes/sleeps, KV loaded/stored by the offload connector.
3. Contention:
     app-level   per tier (DRAM / SSD), intervals of data jobs per GPU (wake/sleep jobs, offload
                 jobs); seconds where both GPUs had a job on the same tier
     link-level  seconds where both GPUs' NVML rx were above 2 GB/s at once
4. Stall: per GPU, union of swap-wait and frozen intervals of its requests, share of the workload;
   contention extra = for wake and load jobs that overlapped the other GPU on the same tier,
   duration - bytes / (median solo rate of that tier and kind in the run), inside the stall union.
usage: python agentx2_report.py <out.md> <run_dir> [...]
"""

import csv
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(__file__))
from agentx_report import cfg, intersect, load, q, total, union, jobs as tiered_jobs  # noqa: E402

GIB = 1 << 30


def tier_of_path(path):
    """Tier of the offload connector's GPU-side transfers for a KVOFF path."""
    return "SSD" if path == "dram+phoenix" else "DRAM"


def minus(iv, cut):
    """Parts of the intervals iv outside the union cut."""
    out = []
    for a, b in union(iv):
        for c, d in cut:
            if d <= a or c >= b:
                continue
            if c > a:
                out.append([a, c])
            a = max(a, d)
            if a >= b:
                break
        if a < b:
            out.append([a, b])
    return out


def asleep_intervals(swaps):
    """instance -> [[sleep start, next wake end]]"""
    out, open_ = {}, {}
    for s in sorted(swaps, key=lambda x: x["t_unix"]):
        i = s["instance"]
        if s["action"] == "sleep":
            open_[i] = s["t_unix"]
        elif s["action"] == "wake" and i in open_:
            out.setdefault(i, []).append([open_.pop(i), s["t_unix"] + s["duration_s"]])
    return out


def nvml_series(run):
    path = os.path.join(run, "pcie_nvml.csv")
    ser = {}
    if not os.path.exists(path):
        return ser
    with open(path) as f:
        for row in csv.DictReader(f):
            ser.setdefault((int(row["gpu"]), row["dir"]), []).append((float(row["t"]), float(row["mbs"])))
    for k in ser:
        ser[k].sort()
    return ser


def integrate(points, t_lo, t_hi):
    tot = 0.0
    for (t0, v), (t1, _) in zip(points, points[1:]):
        if t0 >= t_lo and t1 <= t_hi:
            tot += v * (t1 - t0)
    return tot * 1e6  # MB/s * s -> bytes (MB = 1e6 B as written by pcie_monitor)


def busy_intervals(points, thr_mbs, t_lo, t_hi):
    iv = []
    for (t0, v), (t1, _) in zip(points, points[1:]):
        if v >= thr_mbs and t0 >= t_lo and t1 <= t_hi:
            iv.append([t0, t1])
    return union(iv)


def disk_bytes(run, t_lo, t_hi):
    path = os.path.join(run, "pcie.csv")
    rd = wr = 0.0
    busy = []
    if not os.path.exists(path):
        return 0, 0, 0
    prev = None
    with open(path) as f:
        for row in csv.DictReader(f):
            t = float(row["t"])
            r = float(row.get("nvme1n1_read_mbs", 0)) + float(row.get("nvme2n1_read_mbs", 0))
            w = float(row.get("nvme1n1_write_mbs", 0)) + float(row.get("nvme2n1_write_mbs", 0))
            if prev and t_lo <= prev[0] and t <= t_hi:
                dt = t - prev[0]
                rd += prev[1] * dt * 1e6
                wr += prev[2] * dt * 1e6
                if prev[1] + prev[2] > 500:
                    busy.append([prev[0], t])
            prev = (t, r, w)
    return rd, wr, total(union(busy))


def match_stats(cands, admitted_t, prompt_len, used):
    """vLLM ignores X-Request-Id here, so a client request is matched to vLLM's record on the same
    instance with the same prompt length and the arrival time closest to its admission (<= 5 s)."""
    best = None
    for v in cands:
        if v["request_id"] in used or v["num_prompt_tokens"] != prompt_len:
            continue
        d = abs(v["arrival_t"] - admitted_t)
        if d <= 5 and (best is None or d < best[0]):
            best = (d, v)
    if best:
        used.add(best[1]["request_id"])
        return best[1]
    return None


def analyze(run):
    c = cfg(run)
    t_lo, t_hi = float(c["workload_start"]), float(c.get("workload_end", "inf"))
    path = c.get("kvoff") or c.get("paths", "?")
    reqs = load(os.path.join(run, "requests.jsonl"))
    prox = {p["id"]: p for p in load(os.path.join(run, "proxy_requests.jsonl"))}
    swaps = load(os.path.join(run, "swaps.jsonl"))
    asleep = asleep_intervals(swaps)
    gpus = sorted({int(i["gpu"]) for i in swaps} | {r["gpu"] for r in reqs})
    stats, xfers, kvoff = {}, [], []
    stats_by_inst, used = {}, set()
    for f in glob.glob(os.path.join(run, "reqstats_*.jsonl")):
        inst = os.path.basename(f)[len("reqstats_"):-len(".jsonl")]
        for r in load(f):
            stats[r["request_id"]] = r
            stats_by_inst.setdefault(inst, []).append(r)
    for f in glob.glob(os.path.join(run, "kvxfer_*.jsonl")):
        inst = os.path.basename(f)[len("kvxfer_"):-len(".jsonl")]
        for r in load(f):
            r["instance"], r["gpu"] = inst, int(inst[1:].split("_")[0])
            xfers.append(r)
    for f in glob.glob(os.path.join(run, "kvoff_*.jsonl")):
        inst = os.path.basename(f)[len("kvoff_"):-len(".jsonl")]
        for r in load(f):
            r["instance"], r["gpu"] = inst, int(inst[1:].split("_")[0])
            kvoff.append(r)
    loads_by_req = {}
    for x in xfers:
        if x["kind"] == "load" and x.get("req_id"):
            loads_by_req.setdefault(x["req_id"].rsplit("-", 1)[0], []).append(x)

    res = {"name": os.path.basename(run.rstrip("/")), "path": path, "workload_s": t_hi - t_lo,
           "n": len(reqs), "ok": sum(r["ok"] for r in reqs),
           "router": {k: sum(1 for r in reqs if r.get("route") == k) for k in ("awake", "cold", None)}}

    # 1. TTFT breakdown
    rows = []
    for r in reqs:
        if not r.get("first_token_t"):
            continue
        rid = r["id"]
        p = prox.get(rid, {})
        sw = p.get("swap_wait_s") or 0.0
        ttft = r["first_token_t"] - r["sent_t"]
        inst = f"g{r['gpu']}_a{ {'L': 1, 'M': 2, 'S': 3}[r['target']] }"
        adm = r["sent_t"] + sw
        frozen = total(intersect([[adm, r["first_token_t"]]], union(asleep.get(inst, []))))
        vs = match_stats(stats_by_inst.get(inst, []), adm, r["prompt_len"], used)
        queue = vs["queue_s"] if vs else 0.0
        ld = sum(x["transfer_s"] or 0 for x in loads_by_req.get(vs["request_id"], [])) if vs else 0.0
        prefill = max(0.0, ttft - sw - frozen - queue - ld)
        rows.append({"id": rid, "gpu": r["gpu"], "target": r["target"], "ttft": ttft, "swap_wait": sw,
                     "frozen": frozen, "queue": queue, "load": ld, "prefill": prefill,
                     "decode": vs["decode_s"] if vs else None,
                     "cached_tokens": vs["num_cached_tokens"] if vs else None,
                     "prompt_tokens": vs["num_prompt_tokens"] if vs else None,
                     "preemptions": vs["num_preemptions"] if vs else None})
    with open(os.path.join(run, "ttft_breakdown.csv"), "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    parts = ("swap_wait", "frozen", "queue", "load", "prefill")
    res["ttft"] = {}
    for grp, sel in [("all", rows)] + [(f"target {t}", [x for x in rows if x["target"] == t]) for t in "LMS"]:
        if not sel:
            continue
        res["ttft"][grp] = {"n": len(sel), "p50": q([x["ttft"] for x in sel], .5), "p90": q([x["ttft"] for x in sel], .9),
                            "p99": q([x["ttft"] for x in sel], .99), "mean": st.fmean(x["ttft"] for x in sel),
                            **{f"mean_{k}": st.fmean(x[k] for x in sel) for k in parts},
                            "mean_decode": st.fmean(x["decode"] for x in sel if x["decode"] is not None)
                            if any(x["decode"] is not None for x in sel) else float("nan"),
                            "cache_hit_frac": (sum(x["cached_tokens"] or 0 for x in sel) /
                                               max(1, sum(x["prompt_tokens"] or 0 for x in sel)))}

    # data jobs: (gpu, op, tier, t0, t1, bytes, src)
    J = [(j[0], j[2], j[3], j[4], j[5], j[6], "swap") for j in tiered_jobs(run)]
    off_tier = tier_of_path(path)
    if kvoff:
        for x in kvoff:
            J.append((x["gpu"], x["dir"], "SSD", x["t_start"], x["t_end"], x["bytes"], "kvoff"))
    else:
        for x in xfers:
            if x.get("transfer_s"):
                J.append((x["gpu"], "load" if x["kind"] == "load" else "save", off_tier,
                          x["seen_done_t"] - x["transfer_s"], x["seen_done_t"], x["bytes"] or 0, "kvoff"))
    J = [j for j in J if j[4] > t_lo and j[3] < t_hi and j[4] > j[3]]

    # 2. traffic
    ser = nvml_series(run)
    traffic = {}
    for g in gpus:
        traffic[g] = {"rx_GiB": integrate(ser.get((g, "rx"), []), t_lo, t_hi) / GIB,
                      "tx_GiB": integrate(ser.get((g, "tx"), []), t_lo, t_hi) / GIB,
                      **{f"{src}_{op}_GiB": sum(j[5] for j in J if j[0] == g and j[6] == src and j[1] == op) / GIB
                         for src in ("swap", "kvoff") for op in ("load", "save")}}
    rd, wr, disk_busy = disk_bytes(run, t_lo, t_hi)
    res["traffic"] = {"per_gpu": traffic, "nvme_read_GiB": rd / GIB, "nvme_write_GiB": wr / GIB,
                      "nvme_busy_s": disk_busy}

    # 3. contention
    cont = {}
    if len(gpus) == 2:
        a, b = gpus
        for tier in ("DRAM", "SSD"):
            ua = union([[j[3], j[4]] for j in J if j[0] == a and j[2] == tier])
            ub = union([[j[3], j[4]] for j in J if j[0] == b and j[2] == tier])
            both = total(intersect(ua, ub))
            cont[tier] = {"busy_s": {a: total(ua), b: total(ub)}, "both_s": both,
                          "share_of_busy": {g: both / total(u) if total(u) else float("nan")
                                            for g, u in ((a, ua), (b, ub))}}
        ra = busy_intervals(ser.get((a, "rx"), []), 2000, t_lo, t_hi)
        rb = busy_intervals(ser.get((b, "rx"), []), 2000, t_lo, t_hi)
        cont["link_rx_over_2GBs"] = {"busy_s": {a: total(ra), b: total(rb)}, "both_s": total(intersect(ra, rb))}
    res["contention"] = cont

    # 4. stall
    solo = {}
    for tier in ("DRAM", "SSD"):
        for op in ("load",):
            rates = []
            for j in J:
                if j[2] != tier or j[1] != op or len(gpus) != 2:
                    continue
                other = [g for g in gpus if g != j[0]][0]
                ou = union([[k[3], k[4]] for k in J if k[0] == other and k[2] == tier])
                if total(intersect([[j[3], j[4]]], ou)) == 0 and j[5] > 64 << 20:
                    rates.append(j[5] / (j[4] - j[3]))
            solo[(tier, op)] = st.median(rates) if rates else None
    stall = {}
    for g in gpus:
        iv_sw, iv_fr = [], []
        for x in rows:
            if x["gpu"] != g:
                continue
            r = next(r for r in reqs if r["id"] == x["id"])
            if x["swap_wait"] > 0:
                iv_sw.append([r["sent_t"], r["sent_t"] + x["swap_wait"]])
            if x["frozen"] > 0:
                adm = r["sent_t"] + x["swap_wait"]
                iv_fr += intersect([[adm, r["first_token_t"]]], union(asleep.get(f"g{g}_a{ {'L': 1, 'M': 2, 'S': 3}[x['target']] }", [])))
        su_sw, su_fr = union(iv_sw), union(iv_fr)
        su = union(iv_sw + iv_fr)
        extra = []
        other = [o for o in gpus if o != g]
        for j in J:
            if j[0] != g or j[1] != "load" or not other:
                continue
            rate = solo.get((j[2], "load"))
            ou = union([[k[3], k[4]] for k in J if k[0] == other[0] and k[2] == j[2]])
            if not rate or total(intersect([[j[3], j[4]]], ou)) == 0:
                continue
            ex = (j[4] - j[3]) - j[5] / rate
            if ex > 0:
                extra.append([j[4] - ex, j[4]])
        ex_s = total(intersect(union(extra), su))
        W = res["workload_s"]
        # GPU-side stall: a sleep or wake runs on this GPU while no awake instance on it has a
        # request to work on (admitted, not frozen). NVML util cannot tell: the weight copies
        # themselves show up as util > 0.
        computing = []
        for x in rows:
            if x["gpu"] != g:
                continue
            r = next(r for r in reqs if r["id"] == x["id"])
            inst = f"g{g}_a{ {'L': 1, 'M': 2, 'S': 3}[x['target']] }"
            adm, done = r["sent_t"] + x["swap_wait"], r.get("done_t") or r["first_token_t"]
            computing += minus([[adm, done]], union(asleep.get(inst, [])))
        computing = union(computing)
        sw_iv = {a: union([[s["t_unix"], s["t_unix"] + s["duration_s"]] for s in swaps
                           if int(s["gpu"]) == g and s["action"] == a]) for a in ("wake", "sleep")}
        blocked = {a: minus(iv, computing) for a, iv in sw_iv.items()}
        stall[g] = {"stall_s": total(su), "stall_share": total(su) / W, "contention_extra_s": ex_s,
                    # swap wait / frozen each as the union over the GPU's requests; both_s: seconds
                    # where one request waited for a wake while another was frozen (stall_s counts it once)
                    "swap_wait_s": total(su_sw), "frozen_s": total(su_fr),
                    "both_s": total(intersect(su_sw, su_fr)),
                    "gpu_wake_s": total(blocked["wake"]),
                    "gpu_sleep_s": total(minus(blocked["sleep"], blocked["wake"])),
                    "gpu_stall_s": total(union(blocked["wake"] + blocked["sleep"])),
                    "gpu_stall_share": total(union(blocked["wake"] + blocked["sleep"])) / W,
                    "swap_overlap_compute_s": total(intersect(union(sw_iv["wake"] + sw_iv["sleep"]), computing)),
                    "contention_share": ex_s / W, "contention_share_of_stall": ex_s / total(su) if total(su) else float("nan"),
                    "wakes": sum(1 for s in swaps if int(s["gpu"]) == g and s["action"] == "wake")}
    res["stall"] = stall
    res["solo_load_GiBs"] = {f"{k[0]}": (v / GIB if v else None) for k, v in solo.items()}
    return res


def fmt(x, d=2):
    return "-" if x is None or x != x else f"{x:.{d}f}"


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    R = [analyze(r) for r in runs]
    L = ["# AgentX round 2: TTFT, traffic, contention, stall", ""]
    for r in R:
        L.append(f"- `{r['name']}` ({r['path']}): {r['ok']}/{r['n']} ok, workload {r['workload_s']:.0f} s, "
                 f"router awake/cold = {r['router'].get('awake', 0)}/{r['router'].get('cold', 0)}")
    L += ["", "## 1. TTFT (s) and its parts (means)", "",
          "| path | group | n | p50 | p90 | p99 | mean | swap wait | frozen | queue | offload load | prefill | decode | prefix hit frac |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R:
        for g, v in r["ttft"].items():
            L.append(f"| {r['path']} | {g} | {v['n']} | {fmt(v['p50'])} | {fmt(v['p90'])} | {fmt(v['p99'])} | {fmt(v['mean'])} | "
                     f"{fmt(v['mean_swap_wait'])} | {fmt(v['mean_frozen'])} | {fmt(v['mean_queue'])} | {fmt(v['mean_load'])} | "
                     f"{fmt(v['mean_prefill'])} | {fmt(v['mean_decode'])} | {fmt(v['cache_hit_frac'])} |")
    L += ["", "## 2. Traffic (GiB over the workload)", "",
          "| path | GPU | NVML rx | NVML tx | wake (weights) | sleep (weights) | KV offload load | KV offload store |",
          "|---|---|---|---|---|---|---|---|"]
    for r in R:
        for g, t in r["traffic"]["per_gpu"].items():
            L.append(f"| {r['path']} | {g} | {fmt(t['rx_GiB'],1)} | {fmt(t['tx_GiB'],1)} | {fmt(t['swap_load_GiB'],1)} | "
                     f"{fmt(t['swap_save_GiB'],1)} | {fmt(t['kvoff_load_GiB'],1)} | {fmt(t['kvoff_save_GiB'],1)} |")
        L.append(f"| {r['path']} | NVMe (both members) | read {fmt(r['traffic']['nvme_read_GiB'],1)} | write {fmt(r['traffic']['nvme_write_GiB'],1)} | busy {fmt(r['traffic']['nvme_busy_s'],0)} s | | | |")
    L += ["", "## 3. Contention (both GPUs moving data at once)", "",
          "| path | measure | busy GPU 6 / 7 (s) | both (s) | share of 6 / 7 busy time |", "|---|---|---|---|---|"]
    for r in R:
        for k, v in r["contention"].items():
            gs = list(v["busy_s"])
            sh = v.get("share_of_busy", {})
            L.append(f"| {r['path']} | {k} | {fmt(v['busy_s'][gs[0]],1)} / {fmt(v['busy_s'][gs[1]],1)} | {fmt(v['both_s'],1)} | "
                     + (f"{fmt(100*sh[gs[0]],1)}% / {fmt(100*sh[gs[1]],1)}%" if sh else "") + " |")
    L += ["", "## 4. GPU stall (swap wait + frozen)", "",
          "| path | GPU | wakes | stall (s) | share of workload | contention extra (s) | share of workload | share of stall |",
          "|---|---|---|---|---|---|---|---|"]
    for r in R:
        for g, s in r["stall"].items():
            L.append(f"| {r['path']} | {g} | {s['wakes']} | {fmt(s['stall_s'],1)} | {fmt(100*s['stall_share'],1)}% | "
                     f"{fmt(s['contention_extra_s'],1)} | {fmt(100*s['contention_share'],2)}% | {fmt(100*s['contention_share_of_stall'],1)}% |")
    open(out, "w").write("\n".join(L) + "\n")
    json.dump(R, open(os.path.splitext(out)[0] + ".json", "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    main()
