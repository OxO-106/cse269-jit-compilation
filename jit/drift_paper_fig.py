"""Paper figure: total cost vs price per compile, abrupt and gradual drift (condition "both").

  figures/drift_compile_price.png

    python jit/drift_paper_fig.py        (needs matplotlib)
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
FIG = ROOT / "figures"
TEXT, MUTED, GRID = "#1f2a28", "#56625f", "#e3e7e5"
STYLE = {  # strategy -> (name used in the paper, color, line style)
    "frozen": ("frozen", "#8e9a95", (0, (5, 3))),
    "labels": ("labels", "#8fb4d3", "-"),
    "fixed2000": ("fixed 2000", "#3d6884", "-"),
    "alarm_only": ("alarm_only", "#44785d", "-"),
}
COMPUTE_USD_PER_HOUR = 1.0
plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "legend.fontsize": 12})


def lines(suite: str) -> dict:
    d = ROOT / "runs" / suite
    sums = [json.loads(p.read_text()) for p in sorted(d.glob("s*/summary.json"))]
    cpc = sums[0]["teacher_cost_per_call_usd"]
    out = {}
    for strat in STYLE:
        llm, nc = [], []
        for S in sums:
            r = S["runs"][f"both/{strat}"]
            pre = r["pre_drift"]
            llm.append((r["teacher_calls"] + pre["llm_rate"] * pre["n"]) * cpc)
            nc.append(r["n_compiles"] + pre["n_compiles"])
        out[strat] = (statistics.mean(llm), statistics.mean(nc))
    return out


def lora_points() -> dict:
    S = json.loads((ROOT / "runs" / "drift_lora" / "s0" / "summary.json").read_text())
    pts = {}
    for strat in ("fixed2000", "alarm_only"):
        r = S["runs"][f"both/{strat}"]
        n = r["n_compiles"] + r["pre_drift"]["n_compiles"]
        price = r["compile_s"] / 3600 * COMPUTE_USD_PER_HOUR / n
        pts[strat] = (price, r["cost_usd"] + r["pre_drift"]["cost_usd"])
    return pts


def panel(ax, ls: dict, title: str, lora: dict | None = None) -> float:
    prices = np.logspace(-3, 0, 300)
    ax.set_xscale("log")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for strat, (name, col, lsty) in STYLE.items():
        llm, nc = ls[strat]
        ax.plot(prices, llm + nc * prices, color=col, lw=2.4, ls=lsty, label=name)
    (la, na), (lf, nf) = ls["alarm_only"], ls["fixed2000"]
    be = (la - lf) / (nf - na)
    ax.plot([be], [la + na * be], "o", ms=8, color="white", mec=TEXT, mew=1.8, zorder=5)
    ax.annotate(f"break-even\n≈ \\${be:.2f}", (be, la + na * be), xytext=(0.0016, 2.05), fontsize=11, color=TEXT,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1})
    if lora:
        for strat, (x, y) in lora.items():
            ax.plot([x], [y], "D" if strat == "alarm_only" else "s", ms=8, color=STYLE[strat][1], mec=TEXT,
                    mew=1, zorder=6)
        for strat in lora:
            ax.annotate("LoRA (1 seed)", lora[strat], xytext=(0.03, 2.3), fontsize=11, color=TEXT,
                        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1})
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT)
    ax.set_xlim(0.001, 1)
    ax.set_ylim(1.0, 2.6)
    ax.set_xticks([0.001, 0.01, 0.1, 1])
    ax.set_xticklabels(["\\$0.001", "\\$0.01", "\\$0.10", "\\$1"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"\\${v:.1f}"))
    ax.set_xlabel("Price of one compile")
    return be


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    be_a = panel(axes[0], lines("drift_expensive"), "Abrupt drift", lora_points())
    be_g = panel(axes[1], lines("drift_gradual"), "Gradual drift (2,000-call ramp)")
    axes[0].set_ylabel("Total cost, calls 4,001–10,000")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01), handlelength=2.6)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "drift_compile_price.png", dpi=300)
    print({"break_even_abrupt": be_a, "break_even_gradual": be_g, "lora": lora_points()})


if __name__ == "__main__":
    main()
