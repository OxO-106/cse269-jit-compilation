"""CUSUM drift detection on runtime signals (no ground truth needed).

A one-sided (upward) CUSUM on a standardized per-call signal x:

    S_t = max(0, S_{t-1} + (x_t - mu0) / sigma0 - k),   alarm when S_t > h

mu0 and sigma0 come from a reference window of normal traffic. k (in units of sigma0)
absorbs normal noise; h trades false alarms against detection delay.

`DriftDetector` runs one CUSUM per signal and alarms when any of them crosses h. Signals,
taken from each call where a compiled student was consulted (not cache hits, not
safe-mode calls):

- escalation: 1 if the call went to the teacher, else 0;
- low_conf:   1 - the student's calibrated confidence;
- audit:      on audited calls only, 1 if the student's label differs from the teacher's.
              Audits are rare, so its reference rate is the *expected* error of served
              answers, mean(1 - conf) over served calls: calibrated confidence predicts it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from jit.runtime import Decision

SIGNALS = ("escalation", "low_conf", "audit")


class CUSUM:
    def __init__(self, mu0: float, sigma0: float, k: float = 0.25, h: float = 20.0):
        self.mu0, self.sigma0 = mu0, max(sigma0, 1e-3)
        self.k, self.h = k, h
        self.S = 0.0

    def update(self, x: float) -> bool:
        self.S = max(0.0, self.S + (x - self.mu0) / self.sigma0 - self.k)
        return self.S > self.h


def consulted(d: Decision) -> bool:
    """The student was asked (so the call carries routing signals)."""
    return d.conf is not None


def signals(d: Decision) -> dict[str, float]:
    out = {"escalation": float(d.source == "teacher"), "low_conf": 1.0 - d.conf}
    if d.source == "audit":
        out["audit"] = float(d.student_label != d.label)
    return out


@dataclass
class DriftDetector:
    k: float = 0.25
    h: float = 20.0
    use: tuple[str, ...] = SIGNALS
    ref: dict = field(default_factory=dict)
    charts: dict = field(default_factory=dict)

    def fit(self, reference: list[Decision]) -> "DriftDetector":
        ref = [d for d in reference if consulted(d)]
        if not ref:
            raise ValueError("reference window has no student-consulted calls")
        esc = [float(d.source == "teacher") for d in ref]
        low = [1.0 - d.conf for d in ref]
        served = [1.0 - d.conf for d in ref if d.source in ("student", "audit")]
        mu_e = sum(esc) / len(esc)
        mu_l = sum(low) / len(low)
        sd_l = math.sqrt(sum((x - mu_l) ** 2 for x in low) / len(low))
        mu_a = sum(served) / len(served) if served else 0.05
        self.ref = {"n": len(ref),
                    "escalation": (mu_e, math.sqrt(mu_e * (1 - mu_e))),
                    "low_conf": (mu_l, sd_l),
                    "audit": (mu_a, math.sqrt(mu_a * (1 - mu_a)))}
        self.charts = {s: CUSUM(*self.ref[s], k=self.k, h=self.h) for s in self.use}
        return self

    def update(self, d: Decision) -> list[str]:
        """Feed one call; return the signals that alarm on it (empty list: no alarm)."""
        if not consulted(d):
            return []
        return [s for s, x in signals(d).items() if s in self.charts and self.charts[s].update(x)]

    def state(self) -> dict[str, float]:
        return {s: c.S for s, c in self.charts.items()}
