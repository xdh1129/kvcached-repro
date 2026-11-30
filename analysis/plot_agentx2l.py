"""Three figures for the AgentX round-2 runs results/<prefix>_<path> (default prefix agentx2l_g67:
least-loaded; agentx2f_g67: fixed workload).

  1. L-request TTFT breakdown per path (stacked bar of mean seconds)
  2. Data-movement timeline of one path: DRAM / SSD jobs per GPU and when both GPUs overlap
  3. GPU stall share of the workload per path and GPU, with the contention-caused part

Usage: plot_agentx2l.py <out_dir> [timeline path[,path...], default dram+phoenix] [prefix]
Output files are named <prefix without _g67>_*.png.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agentx2_report import analyze  # noqa: E402
from agentx_report import cfg, intersect, load, union, jobs as tiered_jobs  # noqa: E402
import glob  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PATHS = ["dram+dram", "dram+ssd", "dram+phoenix", "meet+phoenix"]
# reference categorical palette, fixed order (light mode)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": ["Noto Sans CJK TC", "DejaVu Sans"], "font.size": 11,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})


PREFIX = "agentx2l_g67"


def run_dir(p):
    return os.path.join(ROOT, f"{PREFIX}_{p}")


def tag():
    return PREFIX.replace("_g67", "")


def fig_ttft(res, out):
    parts = [("queue", "排隊 (queue)"), ("swap_wait", "等 model 醒 (swap wait)"),
             ("frozen", "被凍結 (frozen)"), ("load", "載回 prefix KV (offload load)"),
             ("prefill", "prefill")]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y = list(range(len(PATHS)))[::-1]
    for yi, p in zip(y, PATHS):
        t = res[p]["ttft"]["target L"]
        left = 0.0
        for (k, _), col in zip(parts, C):
            v = t[f"mean_{k}"]
            ax.barh(yi, v, left=left, height=0.58, color=col, edgecolor="white", linewidth=2)
            left += v
        share = t["mean_queue"] / t["mean"]
        ax.text(left + 1.5, yi, f"{t['mean']:.1f} s  (排隊 {share:.0%})", va="center", color=INK, fontsize=10.5)
    ax.set_yticks(y, PATHS)
    ax.set_xlabel("L request 平均 TTFT (s)")
    ax.set_xlim(0, max(res[p]["ttft"]["target L"]["mean"] for p in PATHS) * 1.32)
    ax.grid(axis="y", visible=False)
    ax.set_title("L 的 TTFT 大部分是排隊，資料搬移只佔幾秒", loc="left", color=INK, fontsize=13)
    ax.legend(handles=[Patch(color=c, label=l) for c, (_, l) in zip(C, parts)], ncol=3, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9.5)
    fig.savefig(os.path.join(out, f"{tag()}_ttft_breakdown.png"))
    plt.close(fig)


def data_jobs(run):
    """(gpu, tier, t0, t1) for every weight swap job and SSD KV-offload job, as the report counts them."""
    J = [(j[0], j[3], j[4], j[5]) for j in tiered_jobs(run)]
    for f in glob.glob(os.path.join(run, "kvoff_*.jsonl")):
        g = int(os.path.basename(f)[len("kvoff_g"):].split("_")[0])
        J += [(g, "SSD", x["t_start"], x["t_end"]) for x in load(f)]
    return [j for j in J if j[3] > j[2]]


def fig_timeline(path, res, out):
    run = run_dir(path)
    c = cfg(run)
    t0, t1 = float(c["workload_start"]), float(c["workload_end"])
    J = [j for j in data_jobs(run) if j[3] > t0 and j[2] < t1]
    rows = [("GPU 6 · DRAM", 6, "DRAM"), ("GPU 7 · DRAM", 7, "DRAM"), ("兩張同時 · DRAM", None, "DRAM"),
            ("GPU 6 · SSD", 6, "SSD"), ("GPU 7 · SSD", 7, "SSD"), ("兩張同時 · SSD", None, "SSD")]
    col = {"DRAM": C[0], "SSD": C[1]}
    fig, ax = plt.subplots(figsize=(11, 3.9))
    for i, (name, g, tier) in enumerate(rows):
        yy = len(rows) - 1 - i
        if g is not None:
            iv = union([[a, b] for gg, tt, a, b in J if gg == g and tt == tier])
            color, h = col[tier], 0.62
        else:
            iv = intersect(union([[a, b] for gg, tt, a, b in J if gg == 6 and tt == tier]),
                           union([[a, b] for gg, tt, a, b in J if gg == 7 and tt == tier]))
            color, h = INK, 0.62
        ax.broken_barh([((a - t0) / 60, max((b - a) / 60, 0.04)) for a, b in iv], (yy - h / 2, h),
                       facecolors=color, edgecolor="none")
        if g is None:
            both = res["contention"][tier]["both_s"]
            ax.text((max(b for _, _, _, b in J) - t0) / 60 * 1.075, yy, f"{both:.1f} s", va="center", color=INK, fontsize=10.5)
    ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows])
    last = max(b for _, _, _, b in J)
    ax.set_xlim(0, (last - t0) / 60 * 1.06)
    ax.set_xlabel(f"workload 開始後 (min)；{(last - t0) / 60:.0f} 分鐘後到結束({(t1 - t0) / 60:.0f} 分鐘)沒有資料搬移")
    ax.grid(axis="y", visible=False)
    ax.axhline(2.5, color=GRID, linewidth=1)
    ax.set_title(f"{path}：兩張 GPU 同時搬資料的時段(黑色)", loc="left", color=INK, fontsize=13)
    fig.savefig(os.path.join(out, f"{tag()}_contention_timeline_{path}.png"))
    plt.close(fig)


def fig_stall(res, out):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    labels, y = [], 0
    ys = []
    for p in PATHS:
        for g in (6, 7):
            s = res[p]["stall"][g]
            stall, ex = s["stall_share"] * 100, s["contention_share"] * 100
            ax.barh(y, stall - ex, height=0.62, color=C[0], edgecolor="white", linewidth=2)
            ax.barh(y, ex, left=stall - ex, height=0.62, color=C[1], edgecolor="white", linewidth=0.5)
            ax.text(stall + 0.08, y, f"{stall:.1f}%   (contention 佔 stall {s['contention_share_of_stall']:.1%})",
                    va="center", color=INK, fontsize=10)
            labels.append(f"{p} · GPU {g}")
            ys.append(y)
            y -= 1
        y -= 0.5
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, max(res[p]["stall"][g]["stall_share"] for p in PATHS for g in (6, 7)) * 100 * 1.75)
    ax.set_xlabel("佔 workload 總時間 (%)")
    ax.grid(axis="y", visible=False)
    sh = [res[p]["stall"][g]["stall_share"] * 100 for p in PATHS for g in (6, 7)]
    ax.set_title(f"GPU stall 只佔總時間 {min(sh):.0f}–{max(sh):.0f}%，contention 造成的更少", loc="left",
                 color=INK, fontsize=13)
    ax.legend(handles=[Patch(color=C[0], label="stall (swap wait + frozen)"),
                       Patch(color=C[1], label="其中 contention 多出的部分")],
              frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9.5)
    fig.savefig(os.path.join(out, f"{tag()}_stall_share.png"))
    plt.close(fig)


def main():
    global PREFIX
    out = sys.argv[1]
    tls = (sys.argv[2] if len(sys.argv) > 2 else "dram+phoenix").split(",")
    if len(sys.argv) > 3:
        PREFIX = sys.argv[3]
    os.makedirs(out, exist_ok=True)
    res = {p: analyze(run_dir(p)) for p in PATHS}
    fig_ttft(res, out)
    for tl in tls:
        fig_timeline(tl, res[tl], out)
    fig_stall(res, out)


if __name__ == "__main__":
    main()
