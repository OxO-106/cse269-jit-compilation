"""Two presentation figures from the expensive-compile suite (runs/drift_expensive, 5 seeds,
condition "both"):

  figures/slide_drift_errors.png  cumulative errors vs always-LLM after the drift
  figures/slide_drift_cost.png    total cost (calls 4,001-10,000) vs price per compile

    python jit/drift_slides.py        (needs matplotlib)
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "drift_expensive"
FIG = ROOT / "figures"
DRIFT = 6000  # last call before the drift
SEEDS = sorted(int(p.name[1:]) for p in RUNS.glob("s*") if (p / "summary.json").exists())

TEXT, MUTED, GRID = "#1f2a28", "#56625f", "#e3e7e5"
# the deck's chart palette (see the Confidence Gate slide)
STYLE = {  # strategy -> (label, color, line style)
    "frozen": ("No recovery", "#8e9a95", (0, (5, 3))),
    "labels": ("Recompile every 250 labels", "#8fb4d3", "-"),
    "fixed2000": ("Periodic (every 2,000 calls)", "#3d6884", "-"),
    "alarm_only": ("Recompile on alarm", "#44785d", "-"),
}
FIGSIZE = (8.39, 4.86)  # the chart card on the deck's chart-left slides
plt.rcParams.update({"font.size": 14, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
                     "legend.fontsize": 13})


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=TEXT)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def cumulative_errors(strategy: str) -> tuple[list[int], np.ndarray]:
    curves = []
    for s in SEEDS:
        r = json.loads((RUNS / f"s{s}" / f"both_{strategy}.json").read_text())
        ws = [w for w in r["windows"] if w["start"] > DRIFT]
        xs = [DRIFT] + [w["start"] + w["n"] - 1 for w in ws]
        ys = np.concatenate([[0.0], np.cumsum([(w["always_llm_accuracy"] - w["accuracy"]) * w["n"] for w in ws])])
        curves.append(ys)
    return xs, np.mean(curves, axis=0)


def fig_errors() -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    _style(ax)
    delays = [json.loads((RUNS / f"s{s}" / "summary.json").read_text())["runs"]["both/alarm_only"]["detection_delay"]
              for s in SEEDS]
    for strat in ("frozen", "fixed2000", "alarm_only"):
        label, col, ls = STYLE[strat]
        xs, ys = cumulative_errors(strat)
        ax.plot(xs, ys, color=col, lw=2.8, ls=ls, label=f"{label}  ({ys[-1]:+.0f})")
    ax.axhline(0, color=TEXT, lw=1.6, ls=(0, (1, 2)), label="Always LLM")
    d = statistics.mean(delays)
    ax.axvline(DRIFT + d, color=MUTED, lw=1.2, ls=":")
    ax.text(DRIFT + d + 50, -10.6, f"CUSUM alarm: {min(delays)}–{max(delays)} calls after drift",
            color=MUTED, fontsize=12, va="bottom")
    ax.set_xlim(DRIFT, 10000)
    ax.set_ylim(-11, 7)
    ax.set_xticks([6000, 7000, 8000, 9000, 10000])
    ax.set_xticklabels(["6,000\n(drift)", "7,000", "8,000", "9,000", "10,000"])
    ax.set_xlabel("Call")
    ax.set_ylabel("Errors vs. always-LLM (cumulative)")
    ax.legend(loc="upper left", frameon=False, handlelength=2.6)
    fig.tight_layout()
    fig.savefig(FIG / "slide_drift_errors.png", dpi=220)
    plt.close(fig)


def fig_cost() -> dict:
    sums = [json.loads((RUNS / f"s{s}" / "summary.json").read_text()) for s in SEEDS]
    cpc = sums[0]["teacher_cost_per_call_usd"]
    prices = np.logspace(-3, 0, 200)
    lines = {}
    for strat in STYLE:
        llm, nc = [], []
        for S in sums:
            r = S["runs"][f"both/{strat}"]
            pre = r["pre_drift"]
            llm.append((r["teacher_calls"] + pre["llm_rate"] * pre["n"]) * cpc)
            nc.append(r["n_compiles"] + pre["n_compiles"])
        lines[strat] = (statistics.mean(llm), statistics.mean(nc))
    r0 = sums[0]["runs"]["both/frozen"]
    always_llm = r0["always_llm_cost_usd"] + r0["pre_drift"]["n"] * cpc

    fig, ax = plt.subplots(figsize=FIGSIZE)
    _style(ax)
    ax.set_xscale("log")
    for strat in ("frozen", "labels", "fixed2000", "alarm_only"):
        label, col, ls = STYLE[strat]
        llm, nc = lines[strat]
        ax.plot(prices, llm + nc * prices, color=col, lw=2.8, ls=ls, label=f"{label}  ({nc:g} compile{'' if nc == 1 else 's'})")
    ax.axhline(always_llm, color=TEXT, lw=1.6, ls=(0, (1, 2)), label="Always LLM")
    (la, na), (lf, nf) = lines["alarm_only"], lines["fixed2000"]
    be = (la - lf) / (nf - na)
    for x, txt in ((0.001, "  logistic regression"), (0.19, "  LoRA (measured)")):
        ax.axvline(x, color=MUTED, lw=1.2, ls=":")
        ax.text(x, 0.15, txt, color=MUTED, fontsize=12, va="bottom")
    ax.plot([be], [la + na * be], "o", ms=10, color="#44785d", mec="white", mew=2, zorder=5)
    ax.annotate(f"break-even ≈ ${be:.2f}", (be, la + na * be), xytext=(0.012, 0.75), color=TEXT, fontsize=13,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1})
    ax.set_xlim(0.001, 1)
    ax.set_ylim(0, 5)
    ax.set_xticks([0.001, 0.01, 0.1, 1])
    ax.set_xticklabels(["$0.001", "$0.01", "$0.10", "$1"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:.0f}"))
    ax.set_xlabel("Price of one compile")
    ax.set_ylabel("Total cost, calls 4,001–10,000")
    ax.legend(loc="upper left", frameon=False, handlelength=2.6)
    fig.tight_layout()
    fig.savefig(FIG / "slide_drift_cost.png", dpi=220)
    plt.close(fig)
    return {"break_even": be, "lines": lines, "always_llm": always_llm}


if __name__ == "__main__":
    fig_errors()
    print(fig_cost())
    print("wrote figures/slide_drift_errors.png, figures/slide_drift_cost.png")
