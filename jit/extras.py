"""Follow-up analyses for the final report, computed from saved results.

- `figure`:  total cost against compile price, per recompile strategy, for the abrupt
             (runs/drift_expensive) and gradual (runs/drift_gradual) suites, with the
             LoRA check (runs/drift_lora/s0) as measured points. -> figures/compile_price.png
- `decider`: 95% confidence intervals and a paired exact McNemar test for the Decider
             against the DeepSeek teacher on the same 350 queries (runs/decider_test.jsonl).
- `prices`:  reruns the no-drift stream (logistic regression, tau=0.8) and recomputes the
             break-even point N* and total cost when the LLM price or the compute price
             changes. Needs the embedding cache (built on first use).
- `sweep`:   tables of CUSUM detection delay and false alarms over a (k, h) grid from
             runs/drift_cusum_sweep/k<k>_h<h>/s<seed>/ (made by `python -m jit.drift
             --suite main --only cusum --k K --h H --out ...`).

Each writes a Markdown table to runs/extras/<name>.md.

Run: python -m jit.extras figure|decider|prices|sweep
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from contextlib import closing

from jit.teacher_cache import CACHE_PATH, RUNS_DIR

FIG = RUNS_DIR.parent / "figures"
OUT = RUNS_DIR / "extras"

# Categorical slots 1-6 of the reference palette (validated: CVD and normal-vision pass;
# three slots are below 3:1 contrast, so every line is also direct-labelled).
STRATEGIES = [  # (key, label, colour, linestyle)
    ("frozen", "frozen", "#2a78d6", (0, (1, 2))),
    ("labels", "every 250 labels", "#eb6834", "-"),
    ("fixed500", "every 500 calls", "#1baf7a", "-"),
    ("fixed1000", "every 1,000 calls", "#eda100", "-"),
    ("fixed2000", "every 2,000 calls", "#e87ba4", "-"),
    ("alarm_only", "only on CUSUM alarm", "#008300", "-"),
]
YMAX = 2.6  # USD; steeper lines leave the plot, and the table has every value
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _write(name: str, lines: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# -- 1. cost against compile price ---------------------------------------------------------


def _suite_costs(suite: str, cond: str = "both") -> dict[str, tuple[float, float]]:
    """strategy -> (mean LLM cost, mean compile count), from the divergence point on."""
    out = {}
    seeds = sorted(p for p in (RUNS_DIR / suite).glob("s*") if p.is_dir())
    sums = [json.loads((p / "summary.json").read_text(encoding="utf-8")) for p in seeds]
    cpc = sums[0]["teacher_cost_per_call_usd"]
    for key, *_ in STRATEGIES:
        rs = [s["runs"][f"{cond}/{key}"] for s in sums]
        llm = [r["teacher_calls"] * cpc + r["pre_drift"]["llm_rate"] * r["pre_drift"]["n"] * cpc for r in rs]
        nc = [r["n_compiles"] + r["pre_drift"]["n_compiles"] for r in rs]
        out[key] = (sum(llm) / len(llm), sum(nc) / len(nc))
    return out


def _break_even(a: tuple[float, float], b: tuple[float, float]) -> float | None:
    """Compile price at which strategies a and b cost the same."""
    (la, na), (lb, nb) = a, b
    return (la - lb) / (nb - na) if nb != na else None


def figure() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    prices = np.logspace(-3, 0, 200)
    suites = [("drift_expensive", "Abrupt drift"), ("drift_gradual", "Gradual drift (2,000-call ramp)")]
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, facecolor=SURFACE)
    lines = ["**Total cost from the divergence point (call 4,001) to call 10,000, under *both*, "
             "by compile price** (LLM calls at list price + compiles × price; mean over 5 seeds)", "",
             "| suite | strategy | compiles | $0.001 | $0.01 | $0.05 | $0.1 | $0.25 | $1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for ax, (suite, title) in zip(axes, suites):
        ax.set_facecolor(SURFACE)
        costs = _suite_costs(suite)
        for key, label, col, ls in STRATEGIES:
            llm, nc = costs[key]
            ys = llm + nc * prices
            ax.plot(prices, ys, color=col, lw=2, ls=ls, label=label, solid_capstyle="round")
            if ys[-1] <= YMAX:  # direct label where the line ends inside the plot
                ax.annotate(label, (prices[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=9, color=INK)
            lines.append(f"| {title.split(' (')[0]} | {label} | {nc:.1f} | "
                         + " | ".join(f"${llm + nc * p:.2f}" for p in (0.001, 0.01, 0.05, 0.1, 0.25, 1.0)) + " |")
        be = _break_even(costs["alarm_only"], costs["fixed2000"])
        if be and 1e-3 < be < 1:
            y = costs["alarm_only"][0] + costs["alarm_only"][1] * be
            ax.plot([be], [y], "o", ms=8, mfc=SURFACE, mec=INK, mew=2, zorder=5)
            ax.annotate(f"break-even ≈ ${be:.2f}/compile\n(alarm-only vs every 2,000)", (be, y),
                        xytext=(0.04, 0.72), textcoords="axes fraction", ha="left", fontsize=9, color=INK,
                        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 1})
        lines.append(f"| {title.split(' (')[0]} | break-even, alarm-only vs every 2,000 calls | | "
                     f"${be:.3f}/compile | | | | | |")
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1)
        ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_xlabel("Price of one compile (USD, log scale)")
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    # LoRA check: measured compile price (mean per compile) and total cost, one seed.
    lora = json.loads((RUNS_DIR / "drift_lora" / "s0" / "summary.json").read_text(encoding="utf-8"))["runs"]
    for key, marker in (("fixed2000", "s"), ("alarm_only", "D")):
        r = lora[f"both/{key}"]
        total = r["cost_usd"] + r["pre_drift"]["cost_usd"]
        per = r["compile_s"] / 3600 / max(1, r["n_compiles"])
        col = dict((k, c) for k, _, c, _ in STRATEGIES)[key]
        axes[0].plot([per], [total], marker, ms=9, color=col, mec=INK, mew=1.2, zorder=6)
        axes[0].annotate(f"LoRA, measured\n{dict((k, l) for k, l, _, _ in STRATEGIES)[key]}: ${total:.2f}",
                         (per, total), xytext=(12, -34) if key == "alarm_only" else (-12, 16),
                         textcoords="offset points", ha="left" if key == "alarm_only" else "right",
                         fontsize=8.5, color=INK)
    axes[0].set_ylabel("Total cost, calls 4,001–10,000 (USD)")
    axes[0].set_ylim(1.0, YMAX)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=6, frameon=False,
               fontsize=9, bbox_to_anchor=(0.005, 0.99))
    fig.suptitle("When compiles get expensive, compiling only on a drift alarm becomes the cheapest "
                 "strategy that still recovers", x=0.01, y=1.04, ha="left", fontsize=12, color=INK)
    fig.text(0.01, -0.04, "Logistic-regression student, 3 unseen domains + OOS 2%→15% from call 6,001, "
             "mean over 5 seeds. Lines: LLM cost + compiles × price. Points: one LoRA seed, compile "
             "time measured and charged at $1/h. Frozen does not recover accuracy.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 0.93, 0.96))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "compile_price.png", dpi=160, bbox_inches="tight", facecolor=SURFACE)
    _write("compile_price", lines)


# -- 2. Decider confidence interval and paired test --------------------------------------


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def decider() -> None:
    rows = [json.loads(line) for line in (RUNS_DIR / "decider_test.jsonl").read_text(encoding="utf-8").splitlines()]
    with closing(sqlite3.connect(CACHE_PATH)) as con:
        teacher = dict(con.execute("SELECT query, label FROM labels"))
    rows = [r for r in rows if r["query"].strip() in teacher]
    n = len(rows)
    d_ok = [r["pred"] == r["true"] for r in rows]
    t_ok = [teacher[r["query"].strip()] == r["true"] for r in rows]
    kd, kt = sum(d_ok), sum(t_ok)
    b = sum(d and not t for d, t in zip(d_ok, t_ok))  # Decider right, teacher wrong
    c = sum(t and not d for d, t in zip(d_ok, t_ok))  # teacher right, Decider wrong
    p = _mcnemar_exact(b, c)
    diff = (kd - kt) / n
    # 95% CI for the paired difference (Wald on discordant pairs).
    se = math.sqrt(b + c - (b - c) ** 2 / n) / n
    lo, hi = _wilson(kd, n), _wilson(kt, n)
    lines = [f"**Decider vs DeepSeek teacher on the same {n} stratified test queries**", "",
             "| model | accuracy | 95% CI (Wilson) |", "|---|---|---|",
             f"| Strands Decider, zero-shot | {kd / n:.1%} ({kd}/{n}) | {lo[0]:.1%}–{lo[1]:.1%} |",
             f"| DeepSeek teacher | {kt / n:.1%} ({kt}/{n}) | {hi[0]:.1%}–{hi[1]:.1%} |", "",
             f"Paired: the Decider is right where the teacher is wrong on {b} queries, and the reverse "
             f"on {c}. Difference {diff:+.1%} (95% CI {diff - 1.96 * se:+.1%} to {diff + 1.96 * se:+.1%}); "
             f"exact McNemar p = {p:.2f}."]
    _write("decider", lines)


# -- 6. price sensitivity of the no-drift stream -------------------------------------------


def prices() -> None:
    import random

    from jit.data import load_split
    from jit.runtime import JITFunction, TeacherTable
    from jit.stream_demo import COMPUTE_USD_PER_HOUR, teacher_cost_per_call

    teacher = TeacherTable()
    truth = {ex.text.strip(): ex.label for ex in load_split("train")}
    qs = [q for q in sorted(truth) if q in teacher]
    random.Random(0).shuffle(qs)
    qs = qs[:6000]
    jit = JITFunction(teacher, target="logreg", tau=0.8, recompile_every=250)
    for q in qs:
        jit(q)
    cpc = teacher_cost_per_call()
    compile_by_step: dict[int, float] = {}
    for c in jit.compiles:
        compile_by_step[c["step"]] = compile_by_step.get(c["step"], 0) + c["compile_s"]
    teacher_calls = sum(d.source == "teacher" for d in jit.log)
    acc = sum(d.label == truth[d.query] for d in jit.log) / len(jit.log)

    def run(llm_mult: float, cpu_mult: float) -> tuple[int | None, float, float]:
        cj = cl = 0.0
        cum = []
        for d in jit.log:
            cl += cpc * llm_mult
            cj += (cpc * llm_mult if d.source == "teacher" else 0.0) \
                + compile_by_step.get(d.step, 0) / 3600 * COMPUTE_USD_PER_HOUR * cpu_mult
            cum.append(cj < cl)
        be = None
        for i in range(len(cum) - 1, -1, -1):  # first call after which JIT stays cheaper
            if not cum[i]:
                be = i + 2 if i + 1 < len(cum) else None
                break
        else:
            be = 1
        return be, cj, cl

    lines = [f"**No-drift stream (6,000 calls, logistic regression, τ=0.8) under other prices.** "
             f"Rerun here: {teacher_calls} teacher calls ({teacher_calls / len(jit.log):.0%}), accuracy {acc:.1%}, "
             f"{len(jit.compiles)} compiles, {sum(c['compile_s'] for c in jit.compiles):.0f} s of compile time. "
             f"Base prices: ${cpc:.5f} per LLM call, ${COMPUTE_USD_PER_HOUR}/h of CPU.", "",
             "| LLM price | CPU price | break-even N* (calls) | JIT cost | always-LLM cost | JIT / always-LLM |",
             "|---|---|---|---|---|---|"]
    for lm, cm in ((1, 1), (0.25, 1), (0.5, 1), (2, 1), (4, 1), (1, 10), (1, 100), (0.25, 10)):
        be, cj, cl = run(lm, cm)
        lines.append(f"| ×{lm:g} | ×{cm:g} | {be if be else 'never'} | ${cj:.2f} | ${cl:.2f} | {cj / cl:.0%} |")
    _write("prices", lines)


# -- 3. CUSUM sensitivity sweep ------------------------------------------------------------


def sweep() -> None:
    base = RUNS_DIR / "drift_cusum_sweep"
    cells = sorted(p for p in base.glob("k*_h*") if p.is_dir())
    lines = ["**CUSUM sensitivity** (main suite, strategy *cusum*, detector reference = last 1,000 "
             "warm-up calls; 5 seeds × 4,000 calls after the drift point per condition)", "",
             "| k (σ) | h | runs with a false alarm, *none* | *new*: alarms / delay mean (range) | "
             "*both*: alarms / delay | *oos*: alarms / delay | excess errors, *both* | cost, *both* |",
             "|---|---|---|---|---|---|---|---|"]

    def key(p):
        k, h = p.name[1:].split("_h")
        return float(k), float(h)

    for cell in sorted(cells, key=key):
        k, h = key(cell)
        per = {}
        for cond in ("none", "new", "both", "oos"):
            rs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(cell.glob(f"s*/{cond}_cusum.json"))]
            per[cond] = rs
        if not per["both"]:
            continue

        def det(rs):
            ds = [r["detection_delay"] for r in rs if r["detection_delay"] is not None]
            if not ds:
                return f"0/{len(rs)}"
            return f"{len(ds)}/{len(rs)} / {sum(ds) / len(ds):.0f} ({min(ds)}–{max(ds)})"

        fa = sum(bool(r["alarms"]) for r in per["none"])
        exc = [r["excess_errors"] for r in per["both"]]
        cost = [r["cost_usd"] for r in per["both"]]
        lines.append(f"| {k:g} | {h:g} | {fa}/{len(per['none'])} | {det(per['new'])} | {det(per['both'])} | "
                     f"{det(per['oos'])} | {sum(exc) / len(exc):+.0f} | ${sum(cost) / len(cost):.2f} |")
    _write("cusum_sweep", lines)


if __name__ == "__main__":
    {"figure": figure, "decider": decider, "prices": prices, "sweep": sweep}[sys.argv[1]]()
