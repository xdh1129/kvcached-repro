"""Report for AgentX replay runs (scripts/run_agent_rr.sh with CLIENT=agentx) on two GPUs.

Per run (one offload configuration), from requests.jsonl, proxy_requests.jsonl and
tiered_<instance>.jsonl:

1. TTFT = first token - sent, measured at the client (includes swap wait in the proxy).
   Groups: all, warm (not the session's first request to that model: AgentX's primer case),
   cold (the request had to wait for a wake, proxy "cold"), by target model.
2. Contention. Every tiered data job is an interval [start, end] on one tier:
     DRAM  (host memory over the switch uplink) or SSD (GDS / Phoenix / POSIX).
   Job -> tier: split/meet jobs are named dram/ssd; plain jobs (weights/kv/state) use the
   run's weights_path / kv_path. Data start/end is used where the store reports it (GDS
   staging, Phoenix). Per tier, "both GPUs busy" = intersection of the two GPUs' interval
   unions. Reported: seconds and share of each GPU's busy time that overlapped the other
   GPU on the same tier; also DRAM-on-one-GPU vs SSD-on-the-other (cross-tier overlap,
   which shares the switch but not the uplink / disks).
   Bandwidth of load jobs (wakes): solo (no overlap with the other GPU's same-tier jobs)
   vs contended (>= 50% of the job overlapped).
3. GPU stall.
     stall      union over requests of [arrive, ready] in the proxy for requests that waited
                for a swap (swap_wait_s > 0): the model cannot run, the GPU waits on data
                movement (sleep of the victim + wake).
     share      stall seconds / workload seconds, per GPU.
     contention part: for each wake, extra = data time - bytes / solo rate of that tier
                (median solo rate of the run's own wakes; jobs in parallel inside one wake
                take the longest). Only the part of extra that lies inside the stall union
                counts; reported as seconds and share of the workload.
usage: python agentx_report.py <out.md> <run_dir> [<run_dir> ...]
"""

import json
import os
import statistics as st
import sys

GIB = 1 << 30
SSD_PATHS = {"ssd", "gds", "phoenix"}


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def cfg(run):
    out = {}
    for line in open(os.path.join(run, "config.txt")):
        if "=" in line:
            k, v = line.rstrip("\n").split("=", 1)
            out[k] = v
    return out


def q(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p
    i = int(k)
    return xs[i] if i + 1 >= len(xs) else xs[i] + (xs[i + 1] - xs[i]) * (k - i)


def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def total(iv):
    return sum(b - a for a, b in iv)


def intersect(u1, u2):
    i = j = 0
    out = []
    while i < len(u1) and j < len(u2):
        a, b = max(u1[i][0], u2[j][0]), min(u1[i][1], u2[j][1])
        if a < b:
            out.append([a, b])
        if u1[i][1] < u2[j][1]:
            i += 1
        else:
            j += 1
    return out


def overlap_len(a, b, u):
    return total(intersect([[a, b]], u))


def tier_of(job, rec):
    if job in ("dram", "ssd"):
        return "DRAM" if job == "dram" else "SSD"
    path = rec["weights_path"] if job in ("weights", "state") else rec["kv_path"]
    return "SSD" if path in SSD_PATHS else "DRAM"


def jobs(run):
    """[(gpu, instance, op, tier, t0, t1, bytes, event index)]"""
    out = []
    for f in sorted(os.listdir(run)):
        if not (f.startswith("tiered_g") and f.endswith(".jsonl")):
            continue
        inst = f[len("tiered_"):-len(".jsonl")]
        gpu = int(inst[1:].split("_")[0])
        for ei, r in enumerate(load(os.path.join(run, f))):
            ev = r.get("event")
            if ev not in ("suspend", "resume"):
                continue
            op = "save" if ev == "suspend" else "load"
            suffix = "_save" if op == "save" else ""
            names = {k[: -len(suffix + "_start_s")] for k in r if k.endswith(suffix + "_start_s")
                     and not k.endswith("_data_start_s")}
            if op == "load":
                names = {n for n in names if not n.endswith("_save")}
            for job in names:
                p = job + suffix
                s, e = r.get(p + "_data_start_s", r[p + "_start_s"]), r.get(p + "_data_end_s", r[p + "_end_s"])
                b = r.get(p + "_bytes", 0)
                if not b or e <= s:
                    continue
                out.append((gpu, inst, op, tier_of(job, r), r["t_unix"] + s, r["t_unix"] + e, b, (inst, ei)))
    # jobs of one sleep/wake on the same tier run in parallel (e.g. weights and KV both from
    # DRAM): merge them into one interval with their summed bytes
    merged = {}
    for j in out:
        k = (j[7], j[3])
        if k in merged:
            m = merged[k]
            merged[k] = (m[0], m[1], m[2], m[3], min(m[4], j[4]), max(m[5], j[5]), m[6] + j[6], m[7])
        else:
            merged[k] = j
    return list(merged.values())


def analyze(run):
    c = cfg(run)
    t_lo, t_hi = float(c["workload_start"]), float(c.get("workload_end", "inf"))
    reqs = [r for r in load(os.path.join(run, "requests.jsonl"))]
    prox = {p["id"]: p for p in load(os.path.join(run, "proxy_requests.jsonl"))}
    gpus = sorted({r["gpu"] for r in reqs})
    res = {"name": os.path.basename(run.rstrip("/")), "paths": c.get("paths", "?"),
           "workload_s": t_hi - t_lo, "n": len(reqs), "ok": sum(r["ok"] for r in reqs)}

    # 1. TTFT
    for r in reqs:
        r["ttft"] = r["first_token_t"] - r["sent_t"] if r["first_token_t"] else None
        p = prox.get(r["id"], {})
        r["cold"] = bool(p.get("swap_wait_s"))
        r["swap_wait"] = p.get("swap_wait_s") or 0.0
    groups = {"all": reqs, "warm": [r for r in reqs if not r["first_of_session"]],
              "cold (waited for a wake)": [r for r in reqs if r["cold"]],
              "no swap wait": [r for r in reqs if not r["cold"]]}
    for t in "LMS":
        groups[f"target {t}"] = [r for r in reqs if r["target"] == t]
    res["ttft"] = {k: {"n": len(v), "p50": q([r["ttft"] for r in v], .5), "p90": q([r["ttft"] for r in v], .9),
                       "p99": q([r["ttft"] for r in v], .99),
                       "mean": st.fmean([r["ttft"] for r in v if r["ttft"] is not None]) if any(r["ttft"] for r in v) else float("nan"),
                       "swap_wait_mean": st.fmean([r["swap_wait"] for r in v]) if v else float("nan")}
                   for k, v in groups.items()}

    # 2. contention
    J = [j for j in jobs(run) if j[5] > t_lo and j[4] < t_hi]
    U = {(g, t): union([[j[4], j[5]] for j in J if j[0] == g and j[3] == t]) for g in gpus for t in ("DRAM", "SSD")}
    Uany = {g: union([[j[4], j[5]] for j in J if j[0] == g]) for g in gpus}
    cont = {}
    if len(gpus) == 2:
        a, b = gpus
        for t in ("DRAM", "SSD"):
            both = intersect(U[(a, t)], U[(b, t)])
            cont[t] = {"busy_s": {g: total(U[(g, t)]) for g in gpus}, "both_s": total(both),
                       "share_of_busy": {g: (total(both) / total(U[(g, t)]) if total(U[(g, t)]) else float("nan")) for g in gpus}}
        cross = total(intersect(U[(a, "DRAM")], U[(b, "SSD")])) + total(intersect(U[(a, "SSD")], U[(b, "DRAM")]))
        cont["cross-tier"] = {"both_s": cross}
        cont["any"] = {"busy_s": {g: total(Uany[g]) for g in gpus}, "both_s": total(intersect(Uany[a], Uany[b]))}
    res["contention"] = cont

    # bandwidth of wake (load) jobs, solo vs contended
    bw = {}
    for t in ("DRAM", "SSD"):
        solo, contd = [], []
        for j in J:
            if j[2] != "load" or j[3] != t or len(gpus) != 2:
                continue
            other = [g for g in gpus if g != j[0]][0]
            f = overlap_len(j[4], j[5], U[(other, t)]) / (j[5] - j[4])
            rate = j[6] / GIB / (j[5] - j[4])
            if f == 0:
                solo.append(rate)
            elif f >= 0.5:
                contd.append(rate)
        bw[t] = {"solo_n": len(solo), "solo_gibs": q(solo, .5), "contended_n": len(contd), "contended_gibs": q(contd, .5)}
    res["load_bw"] = bw

    # 3. stall
    stall = {}
    for g in gpus:
        iv = []
        for r in reqs:
            p = prox.get(r["id"])
            if r["gpu"] == g and p and p.get("swap_wait_s"):
                a = p["ready_s"] - p["swap_wait_s"]
                iv.append([a, p["ready_s"]])
        # proxy times are seconds since proxy start: map with the request's sent_t
        off = [r["sent_t"] - prox[r["id"]]["arrive_s"] for r in reqs if r["gpu"] == g and r["id"] in prox and r["sent_t"]]
        o = st.median(off) if off else 0.0
        su = union([[a + o, b + o] for a, b in iv])
        # contention extra per wake
        extra_iv = []
        by_wake = {}
        for j in J:
            if j[0] == g and j[2] == "load":
                by_wake.setdefault(j[7], []).append(j)
        other = [x for x in gpus if x != g]
        for wjobs in by_wake.values():
            worst = 0.0
            for j in wjobs:
                solo = bw[j[3]]["solo_gibs"]
                if solo != solo or not other:
                    continue
                if overlap_len(j[4], j[5], U[(other[0], j[3])]) == 0:
                    continue
                ideal = j[6] / GIB / solo
                worst = max(worst, (j[5] - j[4]) - ideal)
            if worst > 0:
                end = max(j[5] for j in wjobs)
                extra_iv.append([end - worst, end])
        extra_in_stall = total(intersect(union(extra_iv), su))
        W = res["workload_s"]
        stall[g] = {"stall_s": total(su), "stall_share": total(su) / W,
                    "wake_busy_s": total(union([[j[4], j[5]] for j in J if j[0] == g and j[2] == "load"])),
                    "contention_extra_s": extra_in_stall, "contention_share": extra_in_stall / W,
                    "contention_share_of_stall": extra_in_stall / total(su) if total(su) else float("nan"),
                    "wakes": len(by_wake)}
    res["stall"] = stall
    return res


def fmt(x, d=2):
    return "-" if x != x else f"{x:.{d}f}"


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    R = [analyze(r) for r in runs]
    L = ["# AgentX replay: TTFT, DRAM/SSD contention, GPU stall", ""]
    L += ["Runs: " + ", ".join(f"`{r['name']}` ({r['paths']}, {r['ok']}/{r['n']} ok, {r['workload_s']:.0f} s)" for r in R), ""]
    L += ["## 1. TTFT (s)", "", "| config | group | n | p50 | p90 | p99 | mean | mean swap wait |", "|---|---|---|---|---|---|---|---|"]
    for r in R:
        for k, v in r["ttft"].items():
            L.append(f"| {r['paths']} | {k} | {v['n']} | {fmt(v['p50'])} | {fmt(v['p90'])} | {fmt(v['p99'])} | {fmt(v['mean'])} | {fmt(v['swap_wait_mean'])} |")
    L += ["", "## 2. Contention (both GPUs moving data on the same tier)", "",
          "| config | tier | busy GPU a / b (s) | both busy (s) | share of a / b busy time | solo wake rate (GiB/s, n) | contended wake rate (GiB/s, n) |",
          "|---|---|---|---|---|---|---|"]
    for r in R:
        for t in ("DRAM", "SSD"):
            c = r["contention"].get(t)
            if not c:
                continue
            g = list(c["busy_s"])
            b = r["load_bw"][t]
            L.append(f"| {r['paths']} | {t} | {fmt(c['busy_s'][g[0]],1)} / {fmt(c['busy_s'][g[1]],1)} | {fmt(c['both_s'],1)} | "
                     f"{fmt(100*c['share_of_busy'][g[0]],1)}% / {fmt(100*c['share_of_busy'][g[1]],1)}% | "
                     f"{fmt(b['solo_gibs'],1)} ({b['solo_n']}) | {fmt(b['contended_gibs'],1)} ({b['contended_n']}) |")
        if "cross-tier" in r["contention"]:
            L.append(f"| {r['paths']} | DRAM x SSD (cross) | | {fmt(r['contention']['cross-tier']['both_s'],1)} | | | |")
    L += ["", "## 3. GPU stall (requests waiting for a swap)", "",
          "| config | GPU | wakes | stall (s) | stall share of workload | contention extra in stall (s) | share of workload | share of stall |",
          "|---|---|---|---|---|---|---|---|"]
    for r in R:
        for g, s in r["stall"].items():
            L.append(f"| {r['paths']} | {g} | {s['wakes']} | {fmt(s['stall_s'],1)} | {fmt(100*s['stall_share'],1)}% | "
                     f"{fmt(s['contention_extra_s'],1)} | {fmt(100*s['contention_share'],2)}% | {fmt(100*s['contention_share_of_stall'],1)}% |")
    open(out, "w").write("\n".join(L) + "\n")
    json.dump(R, open(os.path.splitext(out)[0] + ".json", "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    main()
