"""
Regenerate the figures embedded in the top-level README from stored experiment
results. Writes PNGs into docs/assets/.

Run from the repository root:

    python scripts/make_readme_figures.py

Source data lives under analysis/results/ and checkpoints/, both gitignored, so
this script only reruns on a machine that still has the experiment outputs. The
generated PNGs are committed.
"""

import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "docs/assets"
RES = "analysis/results"

INK = "#1a1a1a"
MUTED = "#8a8a8a"
BLUE = "#2b6cb0"
RED = "#c53030"
GREY = "#cbd5e0"

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "font.size": 10,
    "axes.edgecolor": "#d0d0d0",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}  ({os.path.getsize(path)/1024:.0f} KB)")


def exp9_ablation():
    """No sparse manifold, and zeroing the top-50 dims changes nothing anywhere."""
    d = json.load(open(f"{RES}/exp9_active_manifold_v2/results.json"))
    pp = d["per_puzzle"]

    # mean activity per dim across puzzles, sorted, as a cumulative share
    n_dims = len(next(iter(pp.values()))["activity"])
    mean_act = [sum(v["activity"][i] for v in pp.values()) / len(pp) for i in range(n_dims)]
    mean_act.sort(reverse=True)
    total = sum(mean_act)
    cum, run = [], 0.0
    for a in mean_act:
        run += a
        cum.append(run / total)

    rows = []
    for line in open(f"{RES}/exp9_active_manifold_v2/causal_ablation.txt"):
        m = re.match(r"^(\S+)\s+([\d.]+)\s+([\d.]+)\s+([+-][\d.]+)\s+([\d.]+)\s+([+-][\d.]+)", line)
        if m:
            rows.append((float(m.group(2)), float(m.group(3))))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5),
                                 gridspec_kw={"width_ratios": [1.35, 1]})

    a1.plot(range(1, n_dims + 1), cum, color=BLUE, lw=2)
    a1.plot([0, n_dims], [0, 1], color=GREY, lw=1, ls="--")
    top = d["global_top_k_activity_fraction"]
    a1.vlines(50, 0, cum[49], color=RED, lw=1.2)
    a1.plot([50], [cum[49]], "o", ms=5, color=RED)
    a1.annotate(f"top 50 dims hold\nonly {top*100:.1f}% of activity",
                xy=(50, cum[49]), xytext=(95, 0.16), fontsize=9, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    a1.text(300, 0.86, "if activity were spread\nperfectly evenly", fontsize=8.5,
            color=MUTED, ha="center")
    a1.set_xlim(0, n_dims)
    a1.set_ylim(0, 1.02)
    a1.set_xlabel("latent dimensions, sorted by activity")
    a1.set_ylabel("cumulative share of activity")
    a1.set_title("There is no sparse manifold", loc="left", fontsize=11)

    n_solved = sum(1 for b, _ in rows if b >= 0.5)
    for b, ab in rows:
        a2.plot([0, 1], [b, ab], color=GREY, lw=1.2, alpha=0.6, zorder=1)
    a2.plot([0] * len(rows), [r[0] for r in rows], "o", ms=7, color=INK, zorder=2)
    a2.plot([1] * len(rows), [r[1] for r in rows], "o", ms=7, color=RED, zorder=2)
    for y, n in ((1.0, n_solved), (0.0, len(rows) - n_solved)):
        a2.annotate(f"{n} puzzles", xy=(0.5, y), xytext=(0.5, y + 0.09),
                    ha="center", fontsize=9, color=MUTED)
    a2.set_xlim(-0.4, 1.4)
    a2.set_ylim(-0.25, 1.3)
    a2.set_xticks([0, 1])
    a2.set_xticklabels(["baseline", "top-50 zeroed"], fontsize=9)
    a2.set_yticks([0, 1])
    a2.set_yticklabels(["unsolved", "solved"])
    a2.set_title("and removing them costs nothing", loc="left", fontsize=11)
    a2.set_xlabel(f"{len(rows)}/{len(rows)} puzzles unchanged. mean drop 0.0000", fontsize=9)
    save(fig, "exp9_ablation.png")


def expC_novel():
    """Perfect memorisation, zero transfer, for 100k steps."""
    m = [json.loads(l) for l in open(f"{RES}/expC_novel/metrics.jsonl")]
    step = [r["step"] / 1000 for r in m]

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(step, [r["train_exact"] for r in m], color=BLUE, lw=2,
            label="30 training puzzles, exact match")
    ax.plot(step, [r["held_exact"] for r in m], color=RED, lw=2,
            label="10 held-out puzzles, exact match")
    ax.plot(step, [r["held_tok"] for r in m], color=RED, lw=1.2, ls="--", alpha=0.7,
            label="10 held-out puzzles, per-token")
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel("training step (thousands)")
    ax.set_ylabel("accuracy")
    ax.legend(frameon=False, loc="center right", fontsize=9)
    ax.set_title("Train on 30 puzzles, evaluate on 10 never seen", loc="left", fontsize=11)
    ax.annotate("memorised, loss ~1e-5", xy=(100, 1.0), xytext=(58, 0.86),
                fontsize=9, color=BLUE)
    ax.annotate("0.0 at all 50 checkpoints", xy=(60, 0.0), xytext=(40, 0.14),
                fontsize=9, color=RED,
                arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
    save(fig, "expC_novel_eval.png")


def expC_coldstart():
    """Same architecture, same puzzles at train and eval: solves all 40."""
    m = [json.loads(l) for l in open(f"{RES}/expC_v6b/stage0_metrics.jsonl")]
    step = [r["step"] / 1000 for r in m]

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(step, [r["exact"] for r in m], color=BLUE, lw=2, label="exact match")
    ax.plot(step, [r["tok_acc"] for r in m], color=GREY, lw=1.5, label="per-token")
    ax.axhline(1.0, color=MUTED, lw=0.6, ls=":")
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel("training step (thousands)")
    ax.set_ylabel("accuracy")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Demos in context, cold start, 40 puzzles", loc="left", fontsize=11)
    for r in m:
        if r["exact"] >= 1.0:
            ax.annotate(f"100% at {r['step']//1000}k", xy=(r["step"] / 1000, 1.0),
                        xytext=(r["step"] / 1000 - 16, 0.72), fontsize=9, color=BLUE,
                        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
            break
    save(fig, "expC_coldstart.png")


def exp6_demo_vs_test():
    """The model applies the rule to grids it trained on, not to the test grid."""
    d = json.load(open(f"{RES}/exp6_demo_accuracy/results.json"))
    rows = sorted(((v["peak_demo_exact"], v["peak_test_exact"]) for v in d.values()),
                  key=lambda r: (-r[0], -r[1]))
    x = range(len(rows))

    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar(x, [r[0] for r in rows], width=0.8, color=BLUE, label="training grids")
    ax.bar(x, [-r[1] for r in rows], width=0.8, color=RED, label="held-out test grid")
    ax.axhline(0, color="#d0d0d0", lw=0.8)
    ax.set_ylim(-1.15, 1.15)
    ax.set_xlim(-1, len(rows))
    ax.set_xticks([])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticklabels(["1.0", "0.5", "0", "0.5", "1.0"])
    ax.set_ylabel("exact match")
    ax.set_xlabel(f"{len(rows)} ARC puzzles, same puzzle embedding on both sides")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Same rule, same embedding: demo grids above, test grid below",
                 loc="left", fontsize=11)
    save(fig, "exp6_demo_vs_test.png")


def cdfm_v0():
    """CDFM V0 at 5k steps: loss curve and the per-t loss profile."""
    path = "checkpoints/cdfm_v0/k1_rearc_v0/log.jsonl"
    if not os.path.exists(path):
        path = "checkpoints/cdsf_v0/k1_rearc_v0/log.jsonl"
    recs = [json.loads(l) for l in open(path)]
    tr = [r for r in recs if r.get("event") == "train"]
    pt = next(r for r in recs if r.get("event") == "per_t_loss")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.3))

    a1.plot([r["step"] for r in tr], [r["loss"] for r in tr], color=BLUE, lw=1.5)
    a1.set_yscale("log")
    a1.set_xlabel("training step")
    a1.set_ylabel("loss (log scale)")
    a1.set_title("V0 training loss, 5k of 100k steps", loc="left", fontsize=11)

    bins = [(k, v) for k, v in pt.items() if k.startswith("t_")]
    vals = [v for _, v in bins]
    a2.bar(range(len(vals)), vals, width=0.85, color=[RED] + [GREY] * (len(vals) - 1))
    a2.set_xticks([0, len(vals) - 1])
    a2.set_xticklabels(["t=0\napply the rule", "t=1\ncopy the answer"], fontsize=9)
    a2.set_ylabel("cross entropy")
    a2.set_title("loss by bridge position", loc="left", fontsize=11)
    a2.annotate(f"{vals[0]:.3f}", xy=(0, vals[0]), xytext=(0, vals[0] + 0.06),
                ha="center", fontsize=9, color=RED)
    a2.annotate(f"{vals[-1]:.3f}", xy=(len(vals) - 1, vals[-1]),
                xytext=(len(vals) - 1, vals[-1] + 0.06), ha="center", fontsize=9, color=MUTED)
    save(fig, "cdfm_v0_training.png")


if __name__ == "__main__":
    print("generating README figures")
    exp9_ablation()
    expC_novel()
    expC_coldstart()
    exp6_demo_vs_test()
    cdfm_v0()
    print("done")
