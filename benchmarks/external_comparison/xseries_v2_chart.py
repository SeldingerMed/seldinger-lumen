"""X series v2 chart: learning curves on wall-clock time and time-to-90% bars, from xseries_v2_compare JSON.

Top row (one panel per target): success on the 100 frozen evaluation seeds against training wall-clock
hours (checkpoint steps / the run's measured training throughput), one thin line per training seed.
Hollow markers are checkpoints whose evaluation stopped once 90% was out of reach (prefix estimate).
Bottom row: hours to 90% per configuration, mean with 95% t-interval, each seed as a dot; runs that
never reached 90% are counted in the label, not drawn. The supplementary 2,500-step-grid rows
(Amendment 4) appear only in the bottom row, as their own bar.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CMP = "cath" + "sim"
LABEL = {("lumen", "single"): "Lumen, 1 env", ("lumen", "single, 2.5k grid"): "Lumen, 1 env\n(2.5k-step grid)",
         ("lumen", "best"): "Lumen, batched",
         (CMP, "single"): "Cath" + "Sim, 1 env", (CMP, "best"): "Cath" + "Sim, parallel workers"}
TICK = {**LABEL, (CMP, "best"): "Cath" + "Sim,\nparallel workers"}     # bar labels: wrapped so neighbours don't touch
COLOR = {("lumen", "single"): "#2a9d8f", ("lumen", "single, 2.5k grid"): "#7cc5bb", ("lumen", "best"): "#1d6f66",
         (CMP, "single"): "#e76f51", (CMP, "best"): "#b5452b"}
CURVE_KEYS = [k for k in LABEL if k[1] != "single, 2.5k grid"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="X series v2 chart")
    ap.add_argument("--compare", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.loads(Path(a.compare).read_text())
    runs, summ = res["runs"], res["summary"]
    tasks = [t for t in ("bca", "lcca") if any(r["task"] == t for r in runs)]
    fig, axes = plt.subplots(2, len(tasks), figsize=(7 * len(tasks), 9), squeeze=False)
    for j, task in enumerate(tasks):
        ax = axes[0][j]
        xmin = []
        for key in CURVE_KEYS:
            rs = [r for r in runs if (r["sim"], r["config"]) == key and r["task"] == task]
            for i, r in enumerate(rs):
                if not r["train_env_steps_per_s"]:
                    continue
                xs = [p["steps"] / r["train_env_steps_per_s"] / 3600 for p in r["curve"]]
                xmin += xs[:1]
                ys = [100 * p["success"] for p in r["curve"]]
                ax.plot(xs, ys, color=COLOR[key], lw=1.2, alpha=0.8, label=LABEL[key] if i == 0 else None)
                for x, y, p in zip(xs, ys, r["curve"]):
                    ax.plot(x, y, "o", ms=3.5, color=COLOR[key], mfc=COLOR[key] if p["exact"] else "none")
        ax.axhline(90, color="0.5", ls="--", lw=0.8)
        ax.set(title=f"{task.upper()}: success vs training wall-clock", xlabel="training hours",
               ylabel="success on 100 eval seeds (%)", ylim=(-3, 103))
        ax.set_xscale("log")
        if xmin:
            ax.set_xlim(left=0.7 * min(xmin))
        ax.legend(frameon=False, fontsize=8)
        ax = axes[1][j]
        keys = [k for k in LABEL if f"{k[0]}/{k[1]}/{task}" in summ]
        # y range from the seed values and means; an interval running past it (two seeds give a very wide
        # t-interval) is cut at the top edge and its upper end is written beside the bar.
        seen = [r["hours_to_target"] for r in runs if r["task"] == task and r["hours_to_target"] is not None]
        top = 1.45 * max(seen) if seen else None
        for i, key in enumerate(keys):
            g = summ[f"{key[0]}/{key[1]}/{task}"]
            h = g["hours_to_target"]
            mine = [r for r in runs if (r["sim"], r["config"], r["task"]) == (*key, task)]
            if h["mean"] is not None:
                err = None if h["lo"] is None else [[h["mean"] - h["lo"]], [h["hi"] - h["mean"]]]
                ax.bar(i, h["mean"], color=COLOR[key], yerr=err, capsize=4)
                if top and h["hi"] is not None and h["hi"] > top:
                    ax.annotate(f"95% CI to {h['hi']:.1f} h\n({h['n']} seeds reached 90%)", (i, top),
                                xytext=(-6, -22), textcoords="offset points", ha="right", va="top", fontsize=7)
                le = "\u2264 " if any(r.get("reached_at_first_checkpoint") for r in mine
                                       if r["hours_to_target"] is not None) else ""
                ax.annotate(f"{le}{h['mean']:.2f} h", (i, h["mean"]), xytext=(9, 3), textcoords="offset points",
                            ha="left", va="bottom", fontsize=9, fontweight="bold")
            for r in runs:
                if (r["sim"], r["config"], r["task"]) == (*key, task) and r["hours_to_target"] is not None:
                    # "v": reached at the first checkpoint, so the value is an upper bound
                    ax.plot(i, r["hours_to_target"], "kv" if r.get("reached_at_first_checkpoint") else "k.", ms=5)
        ax.set_xticks(range(len(keys)), [f"{TICK[k]}\n{summ[f'{k[0]}/{k[1]}/{task}']['reached']}/"
                                         f"{summ[f'{k[0]}/{k[1]}/{task}']['runs']} reached 90%" for k in keys],
                      fontsize=8)
        ax.set(title=f"{task.upper()}: hours to 90% success (mean, 95% CI)", ylabel="hours")
        if top:
            ax.set_ylim(0, top)
        if any(r.get("reached_at_first_checkpoint") for r in runs if r["task"] == task):
            ax.annotate("\u25bc at or before the first checkpoint (upper bound)", (0.01, 0.98),
                        xycoords="axes fraction", ha="left", va="top", fontsize=7)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160)
    print(a.out)


if __name__ == "__main__":
    main()
