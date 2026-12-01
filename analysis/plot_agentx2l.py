"""Three figures for the AgentX round-2 runs results/<prefix>_<path> (default prefix agentx2l_g67:
least-loaded; agentx2f_g67: fixed workload).

  1. L-request TTFT breakdown per path (stacked bar of mean seconds)
  2. Data-movement timeline of one path: DRAM / SSD jobs per GPU and when both GPUs overlap
  3. GPU stall share of the workload per path and GPU, split into swap wait and frozen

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
from agentx_report import cfg, intersect, load, total, union, jobs as tiered_jobs  # noqa: E402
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


def fig_ttft(res, out, target="L"):
    """Stacked mean TTFT of one target (L, M or S) per path, English, no title; every segment labeled with its seconds:
    inside when wide enough, otherwise above the bar (staggered so labels never overlap)."""
    parts = [("queue", "Queue"), ("swap_wait", "Swap wait (model wake)"), ("frozen", "Frozen"),
             ("load", "Offload load (prefix KV)"), ("prefill", "Prefill")]
    inside_ink = {C[0]: "white", C[1]: "white", C[2]: INK, C[3]: INK, C[4]: INK}
    xmax = max(res[p]["ttft"][f"target {target}"]["mean"] for p in PATHS) * 1.2
    fig, ax = plt.subplots(figsize=(10, 5.6))
    step, h = 1.5, 0.5
    for i, p in enumerate(PATHS):
        yi = (len(PATHS) - 1 - i) * step
        t = res[p]["ttft"][f"target {target}"]
        left, small = 0.0, []
        for (k, _), col in zip(parts, C):
            v = t[f"mean_{k}"]
            ax.barh(yi, v, left=left, height=h, color=col, edgecolor="white", linewidth=1.2)
            if v >= 0.07 * xmax:
                ax.text(left + v / 2, yi, f"{v:.1f} s", ha="center", va="center", fontsize=9.5,
                        color=inside_ink[col])
            elif v >= 0.005:  # ~0 segments (e.g. S queue / frozen) get no label
                small.append((left + v / 2, v, col))
            left += v
        # narrow segments: labels above the bar, left to right, each lifted until it clears the last
        x_text = None
        for xc, v, col in small:
            lab = f"{v:.2f} s" if v < 1 else f"{v:.1f} s"
            xt = xc if x_text is None else max(xc, x_text + 0.052 * xmax)
            x_text = xt
            ax.annotate(lab, xy=(xc, yi + h / 2), xytext=(xt, yi + h / 2 + 0.32), ha="center", va="bottom",
                        fontsize=9, color=INK,
                        arrowprops=dict(arrowstyle="-", color=col, lw=1.2, shrinkA=0, shrinkB=0))
        ax.text(left + 0.012 * xmax, yi, f"{t['mean']:.1f} s", va="center", ha="left", color=INK,
                fontsize=11, fontweight="bold")
    ax.set_yticks([(len(PATHS) - 1 - i) * step for i in range(len(PATHS))], PATHS)
    ax.set_ylim(-0.6, (len(PATHS) - 1) * step + 1.0)
    ax.set_xlabel(f"Mean TTFT of {target} requests (s)")
    ax.set_xlim(0, xmax)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=c, label=l) for c, (_, l) in zip(C, parts)], ncol=3, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=9.5)
    fig.savefig(os.path.join(out, f"{tag()}_ttft_breakdown{'' if target == 'L' else '_' + target}.png"))
    plt.close(fig)


def data_jobs(run):
    """(gpu, tier, t0, t1) for every weight swap job and KV-offload job, as the report counts them:
    SSD-direct jobs (kvoff_*.jsonl) with exact start/end; without them, the OffloadingConnector's
    DRAM jobs (kvxfer_*.jsonl), whose start is seen_done_t - transfer_s."""
    J = [(j[0], j[3], j[4], j[5]) for j in tiered_jobs(run)]
    kvoff = glob.glob(os.path.join(run, "kvoff_*.jsonl"))
    for f in kvoff:
        g = int(os.path.basename(f)[len("kvoff_g"):].split("_")[0])
        J += [(g, "SSD", x["t_start"], x["t_end"]) for x in load(f)]
    if not kvoff:
        for f in glob.glob(os.path.join(run, "kvxfer_*.jsonl")):
            g = int(os.path.basename(f)[len("kvxfer_g"):].split("_")[0])
            J += [(g, "DRAM", x["seen_done_t"] - x["transfer_s"], x["seen_done_t"])
                  for x in load(f) if x.get("transfer_s")]
    return [j for j in J if j[3] > j[2]]


def fig_timeline(path, res, out, bin_s=10.0):
    """Per row, the share of each bin_s-second bin spent moving data, drawn as a step area whose
    height is that share (full row height = the whole bin). Area is proportional to time, so
    short jobs (KV loads/stores of ~0.02 s) are not inflated. The right column gives each row's
    total seconds; the "Both GPUs" rows are the overlap of the two GPUs on that tier."""
    run = run_dir(path)
    c = cfg(run)
    t0, t1 = float(c["workload_start"]), float(c["workload_end"])
    J = [j for j in data_jobs(run) if j[3] > t0 and j[2] < t1]
    rows = [("GPU 6 · DRAM", 6, "DRAM"), ("GPU 7 · DRAM", 7, "DRAM"), ("Both GPUs · DRAM", None, "DRAM"),
            ("GPU 6 · SSD", 6, "SSD"), ("GPU 7 · SSD", 7, "SSD"), ("Both GPUs · SSD", None, "SSD")]
    col = {"DRAM": C[0], "SSD": C[1]}
    last = max(b for _, _, _, b in J)
    nb = int((last - t0) // bin_s) + 1
    edges = [t0 + k * bin_s for k in range(nb + 1)]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    h = 0.86
    for i, (name, g, tier) in enumerate(rows):
        yy = len(rows) - 1 - i
        if g is not None:
            iv = union([[a, b] for gg, tt, a, b in J if gg == g and tt == tier])
            color = col[tier]
        else:
            iv = intersect(union([[a, b] for gg, tt, a, b in J if gg == 6 and tt == tier]),
                           union([[a, b] for gg, tt, a, b in J if gg == 7 and tt == tier]))
            color = INK
        frac = [total(intersect(iv, [[edges[k], edges[k + 1]]])) / bin_s for k in range(nb)]
        xs = [(e - t0) / 60 for e in edges]
        base = yy - h / 2
        ax.fill_between(xs, base, [base + h * f for f in frac] + [base + h * frac[-1]], step="post",
                        color=color, linewidth=0)
        ax.plot([xs[0], xs[-1]], [base, base], color=GRID, linewidth=0.8)
        ax.text(xs[-1] * 1.075, yy, f"{total(iv):.1f} s", va="center", color=INK, fontsize=10.5,
                fontweight="bold" if g is None else "normal")
    ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, (last - t0) / 60 * 1.06)
    ax.set_xlabel(f"Time since workload start (min); bar height = share of each {bin_s:.0f} s spent moving data")
    ax.grid(axis="y", visible=False)
    ax.axhline(2.5, color=GRID, linewidth=1)
    ax.set_title(f"{path}: when both GPUs move data at once (black)", loc="left", color=INK, fontsize=13)
    fig.savefig(os.path.join(out, f"{tag()}_contention_timeline_{path}.png"))
    plt.close(fig)


def fig_stall(res, out):
    """GPU-side stall per path and GPU as a share of the workload: time a sleep or wake runs on
    the GPU while no awake model on it has a request to work on (agentx2_report gpu_*_s).
    Split into wake (weights back to the GPU) and sleep (weights out of the GPU)."""
    segs = [("Wake (load weights into GPU)", C[0], "white", "gpu_wake_s"),
            ("Sleep (save weights out of GPU)", C[2], INK, "gpu_sleep_s")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    labels, ys, y = [], [], 0
    xmax = max(res[p]["stall"][g]["gpu_stall_share"] for p in PATHS for g in (6, 7)) * 100 * 1.35
    for p in PATHS:
        W = res[p]["workload_s"]
        for g in (6, 7):
            s = res[p]["stall"][g]
            left = 0.0
            for _, col, ink, k in segs:
                v = s[k] / W * 100
                ax.barh(y, v, left=left, height=0.62, color=col, edgecolor="white", linewidth=1.2)
                if v >= 0.06 * xmax:
                    ax.text(left + v / 2, y, f"{s[k]:.0f} s", ha="center", va="center", fontsize=9, color=ink)
                left += v
            ax.text(left + 0.012 * xmax, y, f"{s['gpu_stall_share'] * 100:.1f}%  ({s['gpu_stall_s']:.0f} s)",
                    va="center", color=INK, fontsize=10, fontweight="bold")
            labels.append(f"{p} · GPU {g}")
            ys.append(y)
            y -= 1
        y -= 0.5
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("GPU stall: share of total workload time (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=c, label=l) for l, c, _, _ in segs], frameon=False, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9.5)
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
    fig_ttft(res, out, "S")
    for tl in tls:
        fig_timeline(tl, res[tl], out)
    fig_stall(res, out)


if __name__ == "__main__":
    main()
