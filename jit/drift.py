"""Deoptimization under drift: domain shift and rising out-of-scope traffic mid-stream.

Stream (all queries have cached teacher labels, so runs are free and deterministic):
- Warm-up, calls 1..WARM: in-scope queries from 7 of the 10 domains (train split) plus
  P_OOS0 out-of-scope. The JIT runtime starts empty and compiles as usual (label-count
  trigger, 3% audits). Its state at the end of warm-up is the shared starting point.
- Drift, calls WARM+1..WARM+POST, one of four conditions:
    none  - same mix as warm-up (the control);
    new   - NEW_SHARE of in-scope traffic comes from the 3 held-out domains;
    oos   - the out-of-scope share rises to P_OOS1;
    both  - both changes at once.
  The out-of-scope pool merges the train, val and test OOS queries (train alone has 250).
  All conditions draw from the same random numbers, so they differ only by the shift.

Strategies after the drift point, each continuing from a copy of the warm-up state:
    frozen  - no recompiles;
    fixed   - recompile every FIXED_EVERY calls (a true fixed interval);
    labels  - recompile every 250 new teacher labels (the runtime's default trigger);
    cusum   - frozen until the CUSUM detector (jit/cusum.py) alarms, then recover;
    oracle  - recover starting at the true drift point (an upper bound for detection);
    labels_cusum - the label-count trigger plus the detector: on an alarm, safe mode and
              an immediate recompile, while the label-count trigger keeps running.
    *_nosafe - cusum / labels_cusum without safe mode: on an alarm, recompile at once and
              keep serving from the student.
    *_val   - the same, with holdout validation of every recompile.

Recovery (cusum, oracle): safe mode (every call to the teacher) for SAFE_CALLS calls;
recompile; serve from the student again while recompiling every 250 new teacher labels
until a recompile no longer lowers the escalation rate (measured over the 250 consulted
calls after each recompile) by MIN_GAIN; then take a new reference window of REREF_CALLS
consulted calls and re-arm the detector.

Ground truth (the official labels) is used only for scoring.

Run: python -m jit.drift --seeds 0,1,2,3,4   # writes runs/drift/s<seed>/*.json, then aggregates
     python -m jit.drift --aggregate          # runs/drift/aggregate.md over all saved seeds
     python -m jit.drift --plot --seeds 0     # figures/drift_*.png for one seed
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from jit.cusum import DriftDetector, consulted
from jit.data import OOS, SPLITS, domains, load_split
from jit.runtime import JITFunction, TeacherTable
from jit.teacher_cache import RUNS_DIR

OUT = RUNS_DIR / "drift"
FIG = RUNS_DIR.parent / "figures"
COMPUTE_USD_PER_HOUR = 1.0  # same assumption as jit/stream_demo.py
WINDOW = 250


@dataclass(frozen=True)
class Config:
    seed: int = 0
    warm: int = 3000
    post: int = 4000
    p_oos0: float = 0.02  # about the train split's natural OOS share (250 / 15,250)
    p_oos1: float = 0.15  # close to the test split's 18%
    new_share: float = 0.3  # 3 of 10 domains with uniform traffic per domain
    new_domains: tuple[str, ...] = ()  # empty: 3 domains drawn with `seed`
    tau: float = 0.8
    every: int = 250
    audit_rate: float = 0.03
    fixed_every: int = 500
    safe_calls: int = 250
    min_gain: float = 0.02
    reref_calls: int = 500
    k: float = 0.25
    h: float = 20.0
    fork: int = 0  # call after which strategies diverge; 0 = at the drift point (warm)
    ramp: int = 0  # 0: abrupt drift; else new share and OOS rate rise linearly over `ramp` calls
    target: str = "logreg"  # student; "lora" fine-tunes the encoder (slow compiles)

    def fork_at(self) -> int:
        return self.fork or self.warm

    def held_out(self) -> tuple[str, ...]:
        if self.new_domains:
            return tuple(sorted(self.new_domains))
        return tuple(sorted(random.Random(self.seed).sample(list(domains()), 3)))


# -- data -------------------------------------------------------------------------
def truth_table(teacher: TeacherTable) -> dict[str, tuple[str, str]]:
    """query -> (official label, domain), over all splits, for queries the teacher labelled."""
    out: dict[str, tuple[str, str]] = {}
    bad = set()
    for s in SPLITS:
        for ex in load_split(s):
            q = ex.text.strip()
            if q in out and out[q][0] != ex.label:
                bad.add(q)
            out[q] = (ex.label, ex.domain)
    return {q: v for q, v in out.items() if q not in bad and q in teacher}


def make_stream(cfg: Config, cond: str, teacher: TeacherTable) -> list[tuple[str, str]]:
    """[(query, group)] with group in {"old", "new", "oos"}."""
    truth = truth_table(teacher)
    new_d = set(cfg.held_out())
    train = {ex.text.strip() for ex in load_split("train")}
    old = sorted(q for q, (lab, dom) in truth.items() if q in train and lab != OOS and dom not in new_d)
    new = sorted(q for q, (lab, dom) in truth.items() if q in train and dom in new_d)
    oos = sorted(q for q, (lab, _) in truth.items() if lab == OOS)
    for i, pool in enumerate((old, new, oos)):
        random.Random(cfg.seed * 100 + i + 1).shuffle(pool)
    pools = {"old": iter(old), "new": iter(new), "oos": iter(oos)}
    rng = random.Random(cfg.seed)
    out = []
    for t in range(cfg.warm + cfg.post):
        after = t >= cfg.warm
        frac = min(1.0, (t - cfg.warm + 1) / cfg.ramp) if after and cfg.ramp else float(after)
        # frac in {0, 1} reproduces the abrupt streams exactly
        p_oos = (cfg.p_oos1 if frac == 1 else cfg.p_oos0 + (cfg.p_oos1 - cfg.p_oos0) * frac) \
            if cond in ("oos", "both") else cfg.p_oos0
        ns = (cfg.new_share if frac == 1 else cfg.new_share * frac) if cond in ("new", "both") else 0.0
        u1, u2 = rng.random(), rng.random()
        g = "oos" if u1 < p_oos else "new" if u2 < ns else "old"
        out.append((next(pools[g]), g))
    return out


# -- strategies -----------------------------------------------------------------------
class Recovery:
    """Detector-triggered (or oracle-triggered) deoptimization and recompilation.

    own_recompiles=True (cusum, oracle): the runtime never recompiles by itself, so during
    recovery this controller recompiles every cfg.every new teacher labels. False
    (labels_cusum): the runtime keeps its label-count trigger and the controller only adds
    the alarm, the safe-mode period and the immediate recompile after it.
    Recovery ends when the escalation rate measured over the WINDOW consulted calls right
    after a recompile is less than cfg.min_gain below the one measured after the previous
    recompile, i.e. one measurement per compiled version, never mixing two versions.
    """

    def __init__(self, jit: JITFunction, cfg: Config, detector: DriftDetector | None,
                 oracle_step: int | None = None, own_recompiles: bool = True,
                 safe_calls: int | None = None):
        self.jit, self.cfg, self.det, self.oracle_step = jit, cfg, detector, oracle_step
        self.safe_calls = cfg.safe_calls if safe_calls is None else safe_calls
        self.own = own_recompiles
        self.state = "armed"
        self.events: list[dict] = []
        self.n = 0
        self.win: list[bool] | None = None  # None: not measuring
        self.prev: float | None = None
        self.seen = len(jit.compiles)
        self.ref: list = []

    def _event(self, step: int, what: str, **kw) -> None:
        self.events.append({"step": step, "event": what, **kw})

    def after(self, d) -> None:
        cfg, jit = self.cfg, self.jit
        if self.state == "armed":
            fired = self.det.update(d) if self.det else []
            if self.oracle_step is not None and d.step == self.oracle_step:
                fired = ["oracle"]
            if fired:
                self._event(d.step, "alarm", signals=fired)
                if self.safe_calls == 0:  # no safe mode: recompile on what we have, keep serving
                    jit.recompile()
                    self._event(d.step, "recompile_at_alarm")
                    self.state, self.prev = "recover", None
                else:
                    jit.safe_mode, self.state, self.n = True, "safe", 0
        elif self.state == "safe":
            self.n += 1
            if self.n >= self.safe_calls:
                jit.safe_mode = False
                jit.recompile()
                self._event(d.step, "recompile_after_safe")
                self.state, self.prev = "recover", None
        elif self.state == "recover":
            if self.own and jit.new_since_compile >= cfg.every:
                jit.recompile()
                self._event(d.step, "recompile")
            if len(jit.compiles) != self.seen:  # a new version is live: measure it afresh
                self.seen, self.win = len(jit.compiles), []
                return
            if self.win is not None and consulted(d):
                self.win.append(d.source == "teacher")
                if len(self.win) >= WINDOW:
                    f = sum(self.win) / len(self.win)
                    self.win = None
                    if self.prev is not None and self.prev - f < cfg.min_gain:
                        self._event(d.step, "recovered", escalation=f)
                        self.state, self.ref = "reref", []
                    self.prev = f
        elif self.state == "reref":
            if consulted(d):
                self.ref.append(d)
            if len(self.ref) >= cfg.reref_calls:
                if self.det is not None:
                    self.det = DriftDetector(k=cfg.k, h=cfg.h).fit(self.ref)
                self._event(d.step, "rearmed")
                self.state = "armed"


class StartOnAlarm:
    """Uniform suite: no compiles until an alarm (or the true drift point, for the oracle);
    from then on the runtime's default trigger (every cfg.every new teacher labels), which
    never stops. No safe mode, no stopping rule."""

    def __init__(self, jit: JITFunction, cfg: Config, detector: DriftDetector | None,
                 oracle_step: int | None = None):
        self.jit, self.cfg, self.det, self.oracle_step = jit, cfg, detector, oracle_step
        self.events: list[dict] = []
        self.on = False

    def after(self, d) -> None:
        if self.on:
            return
        fired = self.det.update(d) if self.det else []
        if self.oracle_step is not None and d.step == self.oracle_step:
            fired = ["oracle"]
        if fired:
            self.events.append({"step": d.step, "event": "alarm", "signals": fired})
            self.jit.recompile_trigger, self.on = "labels", True


class FixedPlusAlarm:
    """Expensive-compile suite: recompile every N calls; on the first CUSUM alarm, also
    recompile once ALARM_LABELS new teacher labels have arrived since the alarm (which
    restarts the N-call interval). The detector is not re-armed after its first alarm."""

    ALARM_LABELS = 250

    def __init__(self, jit: JITFunction, cfg: Config, detector: DriftDetector):
        self.jit, self.cfg, self.det = jit, cfg, detector
        self.events: list[dict] = []
        self.state, self.mark = "armed", 0

    def after(self, d) -> None:
        if self.state == "armed":
            fired = self.det.update(d)
            if fired:
                self.events.append({"step": d.step, "event": "alarm", "signals": fired})
                self.state, self.mark = "pending", self.jit.n_labels
        elif self.state == "pending" and self.jit.n_labels - self.mark >= self.ALARM_LABELS:
            self.jit.recompile()
            self.events.append({"step": d.step, "event": "recompile_after_alarm"})
            self.state = "done"


def setup_expensive(jit: JITFunction, strategy: str, cfg: Config):
    """Strategies: frozen, labels, fixed<N>, fixed<N>_alarm, alarm_only (frozen + the same
    alarm response as fixed<N>_alarm)."""
    jit.calls_since_compile = 0
    if strategy == "frozen":
        jit.recompile_trigger = "none"
    elif strategy == "alarm_only":
        jit.recompile_trigger = "none"
        return FixedPlusAlarm(jit, cfg, DriftDetector(k=cfg.k, h=cfg.h).fit(jit.log[-1000:]))
    elif strategy == "labels":
        jit.recompile_trigger = "labels"
    elif strategy.startswith("fixed"):
        n = int(strategy.removeprefix("fixed").removesuffix("_alarm"))
        jit.recompile_trigger, jit.recompile_every = "calls", n
        if strategy.endswith("_alarm"):
            return FixedPlusAlarm(jit, cfg, DriftDetector(k=cfg.k, h=cfg.h).fit(jit.log[-1000:]))
    else:
        raise ValueError(strategy)
    return None


def setup_uniform(jit: JITFunction, strategy: str, cfg: Config):
    jit.calls_since_compile = 0
    if strategy == "frozen":
        jit.recompile_trigger = "none"
    elif strategy == "labels":
        jit.recompile_trigger = "labels"
    elif strategy == "fixed":
        jit.recompile_trigger, jit.recompile_every = "calls", cfg.fixed_every
    elif strategy == "cusum":
        jit.recompile_trigger = "none"
        return StartOnAlarm(jit, cfg, DriftDetector(k=cfg.k, h=cfg.h).fit(jit.log[-1000:]))
    elif strategy == "oracle":
        jit.recompile_trigger = "none"
        return StartOnAlarm(jit, cfg, None, oracle_step=cfg.warm + 1)
    else:
        raise ValueError(strategy)
    return None


def setup(jit: JITFunction, strategy: str, cfg: Config) -> Recovery | None:
    nosafe = "_nosafe" in strategy
    safe = 0 if nosafe else None
    strategy = strategy.replace("_nosafe", "")
    base = strategy.removesuffix("_val")
    if strategy.endswith("_val"):
        jit.holdout_every, jit.validate, jit.min_holdout = 5, True, 30
    jit.calls_since_compile = 0
    detector = lambda: DriftDetector(k=cfg.k, h=cfg.h).fit(jit.log[-1000:])  # noqa: E731
    if base == "frozen":
        jit.recompile_trigger = "none"
    elif base == "fixed":
        jit.recompile_trigger, jit.recompile_every = "calls", cfg.fixed_every
    elif base == "labels":
        jit.recompile_trigger = "labels"
    elif base == "labels_cusum":
        jit.recompile_trigger = "labels"
        return Recovery(jit, cfg, detector(), own_recompiles=False, safe_calls=safe)
    elif base == "cusum":
        jit.recompile_trigger = "none"
        return Recovery(jit, cfg, detector(), safe_calls=safe)
    elif base == "oracle":
        jit.recompile_trigger = "none"
        return Recovery(jit, cfg, None, oracle_step=cfg.warm + 1)
    else:
        raise ValueError(strategy)
    return None


def run_one(args: tuple) -> dict:
    cfg, cond, strategy, state, suite = args
    teacher = TeacherTable()
    jit: JITFunction = pickle.loads(state)
    jit.teacher = teacher
    _lora_threads(cfg)
    f0 = cfg.fork_at()
    stream = make_stream(cfg, cond, teacher)[f0:]
    rec = {"uniform": setup_uniform, "expensive": setup_expensive,
           "gradual": setup_expensive, "lora": setup_expensive}.get(suite, setup)(jit, strategy, cfg)
    n_compiles0 = len(jit.compiles)
    detector_ref = rec.det.ref if rec and rec.det else None
    t0 = time.time()
    for q, _ in stream:
        d = jit(q)
        if rec:
            rec.after(d)
    post = jit.log[f0:]
    return {
        "cond": cond, "strategy": strategy,
        "decisions": [(d.step, d.query, d.label, d.source, d.conf, d.student_label) for d in post],
        "groups": [g for _, g in stream],
        "compiles": jit.compiles[n_compiles0:],
        "events": rec.events if rec else [],
        "detector_ref": detector_ref,
        "wall_s": time.time() - t0,
    }


def _lora_threads(cfg: Config) -> None:
    """jit/lora.py sets 16 torch threads on import; on this 10-core Mac 4 is as fast."""
    if cfg.target == "lora":
        import torch

        import jit.lora  # noqa: F401  (its import would reset the thread count)
        torch.set_num_threads(4)


def warm_up(cfg: Config, teacher: TeacherTable) -> JITFunction:
    extra = {}
    if cfg.target == "lora":
        from jit.lora import LoRA

        extra = {"target_factory": LoRA, "calib_folds": 3}  # 3 folds, as in the ladder
        _lora_threads(cfg)
    jit = JITFunction(teacher, target=cfg.target, tau=cfg.tau, recompile_every=cfg.every,
                      audit_rate=cfg.audit_rate, seed=cfg.seed, **extra)
    for q, _ in make_stream(cfg, "none", teacher)[: cfg.fork_at()]:
        jit(q)
    return jit


# -- scoring -------------------------------------------------------------------------
def teacher_cost_per_call() -> float:
    from jit.stream_demo import teacher_cost_per_call as f

    return f()


def score(res: dict, cfg: Config, teacher: TeacherTable, cpc: float) -> dict:
    truth = truth_table(teacher)
    dec, groups = res["decisions"], res["groups"]
    rows = []
    for (step, q, lab, src, conf, slab), g in zip(dec, groups):
        gt = truth[q][0]
        rows.append({"step": step, "g": g, "src": src, "ok": lab == gt, "llm_ok": teacher.table[q] == gt,
                     "paid": src in ("teacher", "audit"), "served_wrong": src == "student" and lab != gt})
    pre = [r for r in rows if r["step"] <= cfg.warm]  # empty unless cfg.fork < cfg.warm
    all_rows, rows = rows, [r for r in rows if r["step"] > cfg.warm]
    n = len(rows)

    def summ(rs):
        m = max(1, len(rs))
        return {"n": len(rs), "accuracy": sum(r["ok"] for r in rs) / m,
                "always_llm_accuracy": sum(r["llm_ok"] for r in rs) / m,
                "llm_rate": sum(r["paid"] for r in rs) / m,
                "served_wrong_rate": sum(r["served_wrong"] for r in rs) / m}

    post_compiles = [c for c in res["compiles"] if c["step"] > cfg.warm]
    pre_compiles = [c for c in res["compiles"] if c["step"] <= cfg.warm]
    compile_s = sum(c["compile_s"] for c in post_compiles)
    teacher_calls = sum(r["paid"] for r in rows)
    windows = []
    for w in range(0, len(all_rows), WINDOW):
        rs = all_rows[w : w + WINDOW]
        windows.append({"start": rs[0]["step"], **summ(rs),
                        "new_accuracy": summ([r for r in rs if r["g"] == "new"])["accuracy"]
                        if any(r["g"] == "new" for r in rs) else None})
    alarms = [e for e in res["events"] if e["event"] == "alarm" and e["step"] > cfg.warm]
    false_alarms = [e["step"] for e in res["events"] if e["event"] == "alarm" and e["step"] <= cfg.warm]
    pre_cost = (sum(r["paid"] for r in pre) * cpc
                + sum(c["compile_s"] for c in pre_compiles) / 3600 * COMPUTE_USD_PER_HOUR)
    out = {
        "cond": res["cond"], "strategy": res["strategy"], "post_calls": n,
        **summ(rows),
        "excess_errors": sum(r["llm_ok"] - r["ok"] for r in rows),
        "excess_errors_first_1000": sum(r["llm_ok"] - r["ok"] for r in rows[:1000]),
        "by_group": {g: summ([r for r in rows if r["g"] == g]) for g in ("old", "new", "oos")},
        "teacher_calls": teacher_calls,
        "n_compiles": len(post_compiles),
        "n_rejected": sum(1 for c in post_compiles if c.get("accepted") is False),
        "pre_drift": {**summ(pre), "n_compiles": len(pre_compiles), "cost_usd": pre_cost,
                      "excess_errors": sum(r["llm_ok"] - r["ok"] for r in pre),
                      "false_alarms": false_alarms} if pre else None,
        "compile_s": compile_s,
        "cost_usd": teacher_calls * cpc + compile_s / 3600 * COMPUTE_USD_PER_HOUR,
        "always_llm_cost_usd": n * cpc,
        "alarms": [a["step"] for a in alarms],
        "detection_delay": (alarms[0]["step"] - cfg.warm) if alarms else None,
        "events": res["events"], "compiles": res["compiles"], "detector_ref": res["detector_ref"],
        "windows": windows,
    }
    return out


def _np(o):
    """JSON fallback for numpy scalars."""
    return o.item() if hasattr(o, "item") else str(o)


RUNS = ([("frozen", c) for c in ("none", "new", "oos", "both")]
        + [(s, "both") for s in ("fixed", "labels", "cusum", "oracle", "labels_cusum",
                                 "labels_val", "cusum_val")]
        + [(s, c) for s in ("labels", "cusum", "labels_cusum") for c in ("none", "new", "oos")]
        + [(s, c) for s in ("cusum_nosafe", "labels_cusum_nosafe") for c in ("both", "new", "none")])


RUNS_UNIFORM = [(s, c) for s in ("frozen", "labels", "fixed", "cusum", "oracle")
                for c in ("none", "new", "oos", "both")]
RUNS_EXPENSIVE = [(s, c) for s in ("frozen", "labels", "fixed500", "fixed1000", "fixed2000",
                                    "fixed500_alarm", "fixed1000_alarm", "fixed2000_alarm", "alarm_only")
                  for c in ("both", "new", "none")]
# Gradual drift: the expensive-compile setup, but the drift ramps up over calls 6,001-8,000.
# The no-drift condition is identical to the expensive suite's, so it is not rerun.
RUNS_GRADUAL = [(s, c) for s, c in RUNS_EXPENSIVE if c != "none"]
# suite -> (output dir, runs, fork, warm)
SUITES = {"main": (OUT, RUNS, 0, 3000), "uniform": (RUNS_DIR / "drift_uniform", RUNS_UNIFORM, 2000, 3000),
          "expensive": (RUNS_DIR / "drift_expensive", RUNS_EXPENSIVE, 4000, 6000),
          "gradual": (RUNS_DIR / "drift_gradual", RUNS_GRADUAL, 4000, 6000)}
SUITE_RAMP = {"gradual": 2000}
# LoRA check of the expensive-compile result: the same setup with a LoRA student, whose
# compiles are really expensive, so their measured CPU time is the compile price. Only the
# strategies that matter for the conclusion; "none" checks for false alarms (with no alarm,
# alarm_only is identical to frozen).
RUNS_LORA = [("frozen", "both"), ("fixed2000", "both"), ("alarm_only", "both"), ("alarm_only", "none")]
SUITES["lora"] = (RUNS_DIR / "drift_lora", RUNS_LORA, 4000, 6000)
SUITE_TARGET = {"lora": "lora"}


def run_seed(cfg: Config, workers: int, only: set[str] | None = None, suite: str = "main") -> None:
    base_out, runs, _, _ = SUITES[suite]
    out = base_out / f"s{cfg.seed}"
    out.mkdir(parents=True, exist_ok=True)
    teacher = TeacherTable()
    print(f"seed {cfg.seed}: held-out domains {cfg.held_out()}", flush=True)
    t0 = time.time()
    jit = warm_up(cfg, teacher)
    jit.teacher = None
    state = pickle.dumps(jit)
    jit.teacher = teacher
    print(f"warm-up: {cfg.fork_at()} calls, {len(jit.compiles)} compiles, {time.time() - t0:.0f}s", flush=True)
    cpc = teacher_cost_per_call()
    warm_rows = [d for d in jit.log]
    truth = truth_table(teacher)
    warm = {"calls": cfg.fork_at(), "compiles": jit.compiles,
            "accuracy": sum(d.label == truth[d.query][0] for d in warm_rows) / len(warm_rows),
            "llm_rate": sum(d.source in ("teacher", "audit") for d in warm_rows) / len(warm_rows),
            "llm_rate_last_1000": sum(d.source in ("teacher", "audit") for d in warm_rows[-1000:]) / 1000}
    summary = {"config": asdict(cfg), "held_out_domains": cfg.held_out(),
               "teacher_cost_per_call_usd": cpc, "warm_up": warm, "runs": {}}
    if only and (out / "summary.json").exists():  # add runs to an existing seed
        summary["runs"] = json.loads((out / "summary.json").read_text(encoding="utf-8"))["runs"]
    jobs = [(cfg, c, s, state, suite) for s, c in runs if not only or s in only]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(run_one, jobs):
            sc = score(res, cfg, teacher, cpc)
            key = f"{res['cond']}/{res['strategy']}"
            (out / f"{res['cond']}_{res['strategy']}.json").write_text(json.dumps(sc, indent=1, default=_np), encoding="utf-8")
            summary["runs"][key] = {k: v for k, v in sc.items() if k not in ("windows", "events", "compiles")}
            print(f"{key:18s} acc={sc['accuracy']:.3f} llm={sc['always_llm_accuracy']:.3f} "
                  f"llm_rate={sc['llm_rate']:.2f} served_wrong={sc['served_wrong_rate']:.3f} "
                  f"excess={sc['excess_errors']:4d} compiles={sc['n_compiles']} "
                  f"delay={sc['detection_delay']} cost=${sc['cost_usd']:.2f} ({res['wall_s']:.0f}s)", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=_np), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="figures from runs/drift/s<seed> (first of --seeds)")
    ap.add_argument("--aggregate", action="store_true", help="tables over all runs/drift/s*/")
    ap.add_argument("--seeds", default="0", help="comma-separated, e.g. 0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--only", default="", help="comma-separated strategies to (re)run, merged into existing results")
    ap.add_argument("--suite", default="main", choices=sorted(SUITES),
                    help="main: strategies diverge at the drift point; uniform: strategies differ only "
                         "in when they recompile, diverging at call 2000")
    ap.add_argument("--h", type=float, default=Config.h)
    ap.add_argument("--k", type=float, default=Config.k)
    ap.add_argument("--out", default="", help="write results here instead of the suite's folder "
                                              "(e.g. for a CUSUM sweep over --k/--h)")
    a = ap.parse_args()
    if a.out:
        SUITES[a.suite] = (Path(a.out), *SUITES[a.suite][1:])
    seeds = [int(x) for x in a.seeds.split(",")]
    if a.plot:
        plot(seeds[0])
        return
    if a.aggregate:
        aggregate(a.suite)
        return
    # One BLAS thread per worker: oversubscribed threads slow compiles ~50x and would
    # inflate the compile time that is charged as cost. Spawned workers inherit this.
    # (LoRA runs one job at a time and lets torch use the cores.)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        if a.suite != "lora":
            os.environ[var] = "1"
    for seed in seeds:
        run_seed(Config(seed=seed, h=a.h, k=a.k, fork=SUITES[a.suite][2], warm=SUITES[a.suite][3],
                        ramp=SUITE_RAMP.get(a.suite, 0), target=SUITE_TARGET.get(a.suite, "logreg")),
                 1 if a.suite == "lora" else a.workers,
                 set(filter(None, a.only.split(","))) or None, a.suite)
    if len(seeds) > 1:
        aggregate(a.suite)


# -- aggregation over seeds ----------------------------------------------------------------
METRICS = {  # name -> (getter, format)
    "accuracy": (lambda r: r["accuracy"] * 100, "{:.1f}"),
    "excess_errors": (lambda r: r["excess_errors"], "{:+.0f}"),
    "excess_first_1000": (lambda r: r["excess_errors_first_1000"], "{:+.0f}"),
    "llm_share": (lambda r: r["llm_rate"] * 100, "{:.0f}%"),
    "new_to_llm": (lambda r: r["by_group"]["new"]["llm_rate"] * 100, "{:.0f}%"),
    "new_served_wrong": (lambda r: r["by_group"]["new"]["served_wrong_rate"] * 100, "{:.1f}%"),
    "compiles": (lambda r: r["n_compiles"], "{:.1f}"),
    "cost": (lambda r: r["cost_usd"], "${:.2f}"),
}
PAIRS = [  # (a, b, condition): report a - b, paired by seed
    ("frozen", "labels", "both"), ("fixed", "labels", "both"), ("cusum", "labels", "both"),
    ("labels_cusum", "labels", "both"), ("oracle", "cusum", "both"), ("labels_val", "labels", "both"),
    ("labels_cusum", "labels", "new"), ("cusum", "labels", "new"),
    ("labels_cusum_nosafe", "labels_cusum", "both"), ("labels_cusum_nosafe", "labels", "both"),
    ("cusum_nosafe", "cusum", "both"), ("cusum_nosafe", "labels", "both"),
    ("labels_cusum_nosafe", "labels_cusum", "new"), ("labels_cusum_nosafe", "labels", "new"),
]


def _ms(xs: list[float]) -> tuple[float, float]:
    import statistics

    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


PAIRS_UNIFORM = [(a_, "labels", c) for a_ in ("frozen", "fixed", "cusum", "oracle")
                 for c in ("both", "new", "oos", "none")] + [("cusum", "oracle", "both")]


PAIRS_EXPENSIVE = ([(f"fixed{n}_alarm", f"fixed{n}", c) for n in (500, 1000, 2000) for c in ("both", "new", "none")]
                   + [("alarm_only", b, c) for b in ("frozen", "fixed2000") for c in ("both", "new", "none")])


def aggregate(suite: str = "main") -> None:
    base_out = SUITES[suite][0]
    pairs = {"uniform": PAIRS_UNIFORM, "expensive": PAIRS_EXPENSIVE,
             "gradual": [p_ for p_ in PAIRS_EXPENSIVE if p_[2] != "none"],
             "lora": [("alarm_only", "frozen", "both"), ("alarm_only", "fixed2000", "both")]}.get(suite, PAIRS)
    dirs = sorted(base_out.glob("s*/summary.json"))
    sums = [json.loads(p.read_text(encoding="utf-8")) for p in dirs]
    seeds = [s["config"]["seed"] for s in sums]
    lines = [f"Seeds: {seeds} (n={len(seeds)}). Cells: mean ± sd over seeds.", ""]
    lines.append("| seed | held-out domains | warm-up LLM share (last 1,000) |")
    lines.append("|---|---|---|")
    for s in sums:
        lines.append(f"| {s['config']['seed']} | {', '.join(s['held_out_domains'])} | "
                     f"{s['warm_up']['llm_rate_last_1000'] * 100:.0f}% |")
    keys = list(sums[0]["runs"])
    agg = {}
    for cond in ("both", "new", "oos", "none"):
        ks = [k for k in keys if k.startswith(cond + "/")]
        lines += ["", f"**Condition: {cond}**", "",
                  "| strategy | " + " | ".join(METRICS) + " | detection delay | alarms |",
                  "|---" * (len(METRICS) + 3) + "|"]
        for k in ks:
            rs = [s["runs"][k] for s in sums if k in s["runs"]]
            cells = []
            agg[k] = {}
            for m, (get, fmt) in METRICS.items():
                mu, sd = _ms([get(r) for r in rs])
                agg[k][m] = (mu, sd)
                cells.append(f"{fmt.format(mu)} ± {fmt.format(sd).lstrip('$+')}" if len(rs) > 1 else fmt.format(mu))
            delays = [r["detection_delay"] for r in rs if r["detection_delay"] is not None]
            n_alarm = sum(bool(r["alarms"]) for r in rs)
            dl = (f"{_ms(delays)[0]:.0f} ({min(delays)}–{max(delays)})" if delays else "–")
            alarm_col = f"{n_alarm}/{len(rs)}" if "cusum" in k.split("/")[1] else "–"
            lines.append(f"| {k.split('/')[1]} | " + " | ".join(cells) + f" | {dl} | {alarm_col} |")
    if suite in ("expensive", "gradual", "lora"):
        cpc = sums[0]["teacher_cost_per_call_usd"]
        prices = (0.001, 0.05, 0.25, 1.0)
        lines += ["", "**Total cost from the divergence point to the end, by compile price** "
                  "(LLM calls at list price + compiles × price; mean over seeds)", "",
                  "| condition/strategy | compiles | " + " | ".join(f"${p_}/compile" for p_ in prices) + " |",
                  "|---" * (len(prices) + 2) + "|"]
        for k in keys:
            rs = [s["runs"][k] for s in sums]
            nc = [r["n_compiles"] + r["pre_drift"]["n_compiles"] for r in rs]
            llm = [r["teacher_calls"] * cpc + r["pre_drift"]["llm_rate"] * r["pre_drift"]["n"] * cpc for r in rs]
            lines.append(f"| {k} | {_ms(nc)[0]:.1f} | " + " | ".join(
                f"${_ms([l_ + n_ * p_ for l_, n_ in zip(llm, nc)])[0]:.2f}" for p_ in prices) + " |")
    if suite in ("uniform", "expensive", "gradual", "lora"):
        lines += ["", "**Before the drift and in total (from the divergence point)**", "",
                  "| condition/strategy | compiles before drift | cost before drift | false alarms | errors vs always-LLM before drift | total cost |",
                  "|---|---|---|---|---|---|"]
        for k in keys:
            rs = [s["runs"][k] for s in sums]
            pre = [r["pre_drift"] for r in rs]
            fa = sum(len(p_["false_alarms"]) for p_ in pre)
            lines.append(f"| {k} | {_ms([p_['n_compiles'] for p_ in pre])[0]:.1f} | "
                         f"${_ms([p_['cost_usd'] for p_ in pre])[0]:.3f} | {fa} | "
                         f"{_ms([p_['excess_errors'] for p_ in pre])[0]:+.1f} | "
                         f"${_ms([p_['cost_usd'] + r['cost_usd'] for p_, r in zip(pre, rs)])[0]:.2f} |")
    lines += ["", "**Paired differences (a − b, same seed and stream)**: mean ± sd, and in how many seeds a is better",
              "", "| a − b | condition | errors vs always-LLM | first 1,000 calls | new domains answered wrong | cost |",
              "|---|---|---|---|---|---|"]
    for a_, b_, cond in pairs:
        ka, kb = f"{cond}/{a_}", f"{cond}/{b_}"
        cells = []
        for m, better_low in (("excess_errors", True), ("excess_first_1000", True),
                              ("new_served_wrong", True), ("cost", True)):
            get, fmt = METRICS[m]
            d = [get(s["runs"][ka]) - get(s["runs"][kb]) for s in sums]
            mu, sd = _ms(d)
            wins = sum(x < 0 for x in d) if better_low else sum(x > 0 for x in d)
            cells.append(f"{fmt.format(mu).replace('$', '$') } ± {fmt.format(sd).lstrip('$+')} ({wins}/{len(d)})")
        lines.append(f"| {a_} − {b_} | {cond} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    (base_out / "aggregate.md").write_text(text + "\n", encoding="utf-8")
    (base_out / "aggregate.json").write_text(json.dumps({"seeds": seeds, "agg": agg}, indent=1), encoding="utf-8")
    print(text)


# -- plots -------------------------------------------------------------------------
def plot(seed: int = 0) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = OUT / f"s{seed}"
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    warm = summ["config"]["warm"]

    def load(cond, strat):
        return json.loads((out / f"{cond}_{strat}.json").read_text(encoding="utf-8"))

    colors = {"frozen": "#888888", "fixed": "#1f77b4", "labels": "#2ca02c", "cusum": "#d62728",
              "oracle": "#9467bd", "labels_cusum": "#ff7f0e"}
    # 1) strategies on "both": accuracy, LLM rate, served-wrong over time
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for s, col in colors.items():
        r = load("both", s)
        xs = [w["start"] for w in r["windows"]]
        axes[0].plot(xs, [w["accuracy"] for w in r["windows"]], color=col, label=s)
        axes[1].plot(xs, [w["llm_rate"] for w in r["windows"]], color=col, label=s)
        axes[2].plot(xs, [w["served_wrong_rate"] for w in r["windows"]], color=col, label=s)
        for a in r["alarms"][:1]:
            for ax in axes:
                ax.axvline(a, color=col, ls=":", lw=1)
    r = load("both", "frozen")
    axes[0].plot([w["start"] for w in r["windows"]], [w["always_llm_accuracy"] for w in r["windows"]],
                 color="black", ls="--", lw=1, label="always-LLM")
    for ax, t in zip(axes, ("accuracy (vs official labels)", "share of calls sent to the LLM",
                            "student answers that are wrong")):
        ax.axvline(warm + 1, color="black", lw=1)
        ax.set_ylabel(t)
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].set_title("Drift at call %d: 3 new domains + OOS 2%%→15%% (windows of %d calls; dotted = first alarm)"
                      % (warm + 1, WINDOW), loc="left", fontsize=10)
    axes[2].set_xlabel("call")
    fig.tight_layout()
    fig.savefig(FIG / "drift_strategies.png", dpi=130)

    # 2) frozen student under each condition
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for cond, col in zip(("none", "new", "oos", "both"), ("#888888", "#1f77b4", "#ff7f0e", "#d62728")):
        r = load(cond, "frozen")
        xs = [w["start"] for w in r["windows"]]
        axes[0].plot(xs, [w["llm_rate"] for w in r["windows"]], color=col, label=cond)
        axes[1].plot(xs, [w["served_wrong_rate"] for w in r["windows"]], color=col, label=cond)
    axes[0].set_ylabel("share sent to the LLM")
    axes[1].set_ylabel("student answers that are wrong")
    for ax in axes:
        ax.set_xlabel("call (frozen student after %d)" % warm)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "drift_frozen.png", dpi=130)

    # 3) cumulative cost after the drift
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cpc = summ["teacher_cost_per_call_usd"]
    for s, col in colors.items():
        r = load("both", s)
        xs = [w["start"] for w in r["windows"]]
        cum, c = [], 0.0
        for w in r["windows"]:
            c += w["llm_rate"] * w["n"] * cpc
            cum.append(c)
        ax.plot(xs, cum, color=col, label=f"{s} (+${r['compile_s'] / 3600:.3f} compile)")
    ax.plot(xs, [cpc * (x - warm + WINDOW - 1) for x in xs], color="black", ls="--", label="always-LLM")
    ax.set_xlabel("call")
    ax.set_ylabel("cumulative LLM cost after drift ($)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "drift_cost.png", dpi=130)
    print("wrote figures/drift_strategies.png, drift_frozen.png, drift_cost.png")


if __name__ == "__main__":
    main()
