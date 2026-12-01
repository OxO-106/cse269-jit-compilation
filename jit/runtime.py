"""The JIT AI Function runtime: serve from a compiled student when it is confident,
escalate to the LLM teacher otherwise, and recompile as teacher labels accumulate.

    jit = JITFunction(teacher=CachedTeacherFn(), target="logreg", tau=0.8)
    label = jit("what's my credit score")          # -> Decision(label, source, conf, ...)

Per call:
1. Exact hit in the teacher-label store -> return the stored teacher label (source "cache").
2. Else, if a student is compiled: predict; if calibrated confidence >= tau (and the
   prediction is not "oos" when escalate_oos) -> return it (source "student").
3. Else call the teacher (source "teacher") and store its label. Only teacher labels are
   ever stored; the student never trains on its own predictions.
4. After every `recompile_every` new teacher labels (and at least `min_train`), recompile:
   fit the target on the store and refit its temperature.

Options for drift experiments (all off by default, so the default behaviour is unchanged):
- recompile_trigger="calls": recompile every `recompile_every` *calls* (a true fixed
  interval) instead of every `recompile_every` new teacher labels ("labels", the default,
  whose interval in calls is recompile_every / escalation rate). "none": never recompile
  automatically; a controller calls `recompile()` itself.
- holdout_every=k: every k-th new teacher label goes to a rolling holdout (the last
  `holdout_size`) instead of the training store. With validate=True a recompile only
  replaces the live student if it scores at least as well on that holdout (see
  `gate_score`); otherwise the old student stays.
- audit_rate=r: with probability r, a query the student would have answered is also sent
  to the teacher (source "audit"); the teacher's label is returned and stored. Audits give
  an unbiased sample of student/teacher disagreement for drift detection and validation.
- safe_mode=True (attribute): every non-cache call goes to the teacher (source "teacher").
- fork(): an independent copy of the current state (student, store, logs) sharing the
  teacher, so several strategies can continue from one warm-up.

`teacher` is any callable query -> label. `CachedTeacherFn` calls the live teacher through
the cache; `TeacherTable` reads only the cache (free and deterministic: for simulations).
Every decision is appended to `self.log` (and optionally a JSONL file) so stream
experiments can compute escalation rate, accuracy and cost over time.
"""

from __future__ import annotations

import asyncio
import json
import pickle
import random
import sqlite3
import time
from collections import deque
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from jit.data import OOS
from jit.students import TARGETS, Calibrated
from jit.teacher_cache import CACHE_PATH, CachedTeacher, prompt_hash


@dataclass
class Decision:
    step: int
    query: str
    label: str
    source: str  # "cache" | "student" | "teacher" | "audit"
    conf: float | None  # student's calibrated confidence (None if no student yet / cache hit)
    student_label: str | None
    latency_s: float
    n_train: int  # teacher labels in the store at decision time
    compile_version: int


class TeacherTable:
    """Teacher labels read from the SQLite cache (no API calls). Raises KeyError on a miss."""

    def __init__(self, model_id: str | None = None, cache_path: Path = CACHE_PATH,
                 *, prompt_digest: str | None = None):
        with closing(sqlite3.connect(f"{cache_path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            if model_id is None or prompt_digest is None:
                try:  # the teacher module needs ai_functions (and a model backend) installed
                    from jit import teacher

                    model_id = model_id or teacher.TEACHER_MODEL_ID
                    prompt_digest = prompt_digest or prompt_hash()
                except Exception:
                    # Replay without the teacher stack: use the cache's only (model, prompt).
                    pairs = db.execute("SELECT DISTINCT model, prompt_hash FROM labels").fetchall()
                    pairs = [p for p in pairs if model_id in (None, p[0]) and prompt_digest in (None, p[1])]
                    if len(pairs) != 1:
                        raise
                    model_id, prompt_digest = pairs[0]
            rows = db.execute(
                "SELECT query, label FROM labels WHERE model=? AND prompt_hash=?",
                (model_id, prompt_digest),
            ).fetchall()
        self.table = dict(rows)
        self.model_id = model_id
        self.calls = 0

    def __call__(self, query: str) -> str:
        self.calls += 1
        return self.table[query.strip()]

    def __contains__(self, query: str) -> bool:
        return query.strip() in self.table


class CachedTeacherFn:
    """Synchronous wrapper around CachedTeacher (live LLM on cache misses)."""

    def __init__(self):
        self.ct = CachedTeacher(concurrency=1)
        self.calls = 0

    def __call__(self, query: str) -> str:
        self.calls += 1
        rec = asyncio.run(self.ct.label(query))
        if rec.label is None:
            raise RuntimeError(f"teacher failed: {rec.error}")
        return rec.label


class JITFunction:
    def __init__(
        self,
        teacher: Callable[[str], str],
        target: str = "logreg",
        tau: float = 0.8,
        recompile_every: int = 250,
        min_train: int = 20,
        escalate_oos: bool = True,
        log_path: Path | None = None,
        target_factory: Callable | None = None,
        *,
        recompile_trigger: str = "labels",
        holdout_every: int = 0,
        holdout_size: int = 500,
        validate: bool = False,
        min_holdout: int = 50,
        wrong_cost: float = 10.0,
        audit_rate: float = 0.0,
        seed: int = 0,
        calib_folds: int = 5,
    ):
        if recompile_trigger not in ("labels", "calls", "none"):
            raise ValueError(f"recompile_trigger must be labels, calls or none, got {recompile_trigger!r}")
        self.teacher = teacher
        self.target = target
        self.make_student = target_factory or TARGETS[target]
        self.tau = tau
        self.recompile_every = recompile_every
        self.min_train = min_train
        self.escalate_oos = escalate_oos
        self.log_path = log_path
        self.recompile_trigger = recompile_trigger
        self.holdout_every = holdout_every
        self.holdout: deque[tuple[str, str]] = deque(maxlen=holdout_size)
        self.validate = validate
        self.min_holdout = min_holdout
        self.wrong_cost = wrong_cost
        self.audit_rate = audit_rate
        self.rng = random.Random(seed)
        self.calib_folds = calib_folds  # temperature cross-fitting folds (LoRA uses 3, as in the ladder)
        self.safe_mode = False
        self.n_labels = 0  # all teacher labels ever obtained (store + holdout)
        self.calls_since_compile = 0
        self.store: dict[str, str] = {}  # query -> teacher label (insertion-ordered)
        self.model: Calibrated | None = None
        self.version = 0
        self.new_since_compile = 0
        self.step = 0
        self.log: list[Decision] = []
        self.compiles: list[dict] = []

    # -- compilation -----------------------------------------------------------
    def gate_score(self, model: Calibrated | None) -> dict:
        """Gated performance on the holdout, judged against the teacher's labels.

        coverage = share the student would answer; wrong = share it would answer with a label
        that differs from the teacher's. score = coverage - wrong_cost * wrong, i.e. one wrong
        answer served costs as much as `wrong_cost` avoided LLM calls.
        """
        if model is None or not self.holdout:
            return {"coverage": 0.0, "wrong": 0.0, "score": 0.0}
        texts = [q for q, _ in self.holdout]
        preds, confs = model.predict(texts)
        served = [c >= self.tau and not (self.escalate_oos and p == OOS) for p, c in zip(preds, confs)]
        n = len(texts)
        cov = float(sum(served) / n)
        wrong = float(sum(bool(s) and p != lab for s, p, (_, lab) in zip(served, preds, self.holdout)) / n)
        return {"coverage": cov, "wrong": wrong, "score": cov - self.wrong_cost * wrong}

    def recompile(self) -> None:
        texts, labs = list(self.store), list(self.store.values())
        t0 = time.perf_counter()
        model = Calibrated(self.make_student, n_folds=getattr(self, "calib_folds", 5)).fit(texts, labs)
        dt = time.perf_counter() - t0
        rec = {"version": self.version + 1, "step": self.step, "n_train": len(texts),
               "classes": len(set(labs)), "T": model.T, "compile_s": dt}
        accept = True
        if self.validate and self.model is not None and len(self.holdout) >= self.min_holdout:
            old, new = self.gate_score(self.model), self.gate_score(model)
            accept = bool(new["score"] >= old["score"])
            rec.update({"holdout_n": len(self.holdout), "old": old, "new": new, "accepted": accept})
        self.new_since_compile = 0
        self.calls_since_compile = 0
        if accept:
            self.model = model
            self.version += 1
        self.compiles.append(rec)

    def _maybe_recompile(self) -> None:
        if len(self.store) < self.min_train or self.recompile_trigger == "none" and self.model is not None:
            return
        if self.model is None:
            self.recompile()
        elif self.recompile_trigger == "labels" and self.new_since_compile >= self.recompile_every:
            self.recompile()
        elif self.recompile_trigger == "calls" and self.calls_since_compile >= self.recompile_every:
            self.recompile()

    def fork(self) -> "JITFunction":
        """An independent deep copy of this runtime's state that shares the same teacher."""
        teacher, self.teacher = self.teacher, None
        try:
            twin = pickle.loads(pickle.dumps(self))
        finally:
            self.teacher = teacher
        twin.teacher = teacher
        return twin

    # -- serving -----------------------------------------------------------------
    def _holdout_index(self) -> set[str] | tuple:
        return {h for h, _ in self.holdout} if self.holdout else ()

    def _ask_teacher(self, q: str) -> str:
        label = self.teacher(q)
        self.n_labels += 1
        if self.holdout_every and self.n_labels % self.holdout_every == 0:
            self.holdout.append((q, label))
        else:
            self.store[q] = label
        self.new_since_compile += 1
        return label

    def __call__(self, query: str, *, force_teacher: bool = False, auto_recompile: bool = True) -> Decision:
        self.step += 1
        self.calls_since_compile += 1
        q = query.strip()
        t0 = time.perf_counter()
        conf = student_label = None
        if q in self.store or q in self._holdout_index():
            label, source = self.store.get(q) or dict(self.holdout)[q], "cache"
        else:
            served = False
            if self.model is not None and not (force_teacher or self.safe_mode):
                (student_label,), confs = self.model.predict([q])
                conf = float(confs[0])
                served = conf >= self.tau and not (self.escalate_oos and student_label == OOS)
            if served and self.audit_rate > 0 and self.rng.random() < self.audit_rate:
                label, source = self._ask_teacher(q), "audit"
            elif served:
                label, source = student_label, "student"
            else:
                label, source = self._ask_teacher(q), "teacher"
        d = Decision(self.step, q, label, source, conf, student_label,
                     time.perf_counter() - t0, len(self.store), self.version)
        self.log.append(d)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")
        if auto_recompile:
            self._maybe_recompile()
        return d
