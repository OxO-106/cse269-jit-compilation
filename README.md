# CSE 269: Just-in-Time AI Compilation

This project studies whether an intent classifier can learn from its own call history and reduce LLM use while maintaining accuracy. We use CLINC150, which has 150 supported intents across 10 domains, plus out-of-scope (OOS) requests.

## Project goals

1. Expose intent classification as an LLM-backed `@ai_function` with a closed output type. Record each call's input, output, decision source, confidence, latency, and cost where available.
2. Compile accumulated teacher labels into a small classifier. Serve high-confidence predictions locally, fall back to the teacher on uncertain or predicted-OOS inputs, and use new teacher labels for subsequent recompiles.
3. Compare compile targets at different label counts. Report accuracy against the official labels, agreement with the teacher, calibration, LLM fallback rate, and compile cost.
4. Run a time-ordered stream to measure cumulative cost and accuracy, estimate the cost break-even point, and test detection and recovery when the request mix changes.

## Current progress

| Work | Status |
| --- | --- |
| Shared teacher and runtime | Implemented. The shared experiments use cached DeepSeek labels and local BGE-small embeddings. The runtime supports exact-cache hits, confidence-based routing, teacher fallback, and periodic recompilation. |
| Compile-target comparison | Completed the initial ladder for exact cache, embedding kNN, logistic regression, MLP, and LoRA at 10, 30, 100, 300, 1,000, and 3,000 training examples. The zero-shot Strands Decider baseline uses a separate 350-query test subset. |
| No-drift stream | Completed a 6,000-call replay. With logistic regression and a threshold of 0.8, accuracy was 92.6% versus 92.2% for always-LLM, and 2,283 calls (38.1%) went to the teacher. Estimated break-even was call 289 under the report's list-price and CPU-cost assumptions. |
| Drift and recovery | Completed over 5 seeds, each with different held-out domains. Three unseen domains plus out-of-scope traffic rising from 2% to 15% appear at call 3,001 of 7,000. A frozen student falls 28 ± 17 answers behind recompiling, and does so in every seed. CUSUM on student confidence detects new domains in every run after 27–87 calls, with no false alarm in 5 no-drift controls. Every recompiling strategy recovers to always-LLM accuracy at 47–52% of its cost. The default label-count trigger is a strong, implicitly drift-adaptive baseline. Adding the detector with a safe mode does not change accuracy measurably and costs about $0.05 more. In a fair comparison, where strategies differ only in when they recompile, starting at the CUSUM alarm matches always recompiling once drift happens. Waiting is worse when nothing alarms: 22 answers behind and $0.14 more with no drift, because the student is still improving. With cheap compiles, always recompile. With expensive compiles (≥ about $0.06 each) and a converged student, compiling only on a CUSUM alarm is the cheapest strategy that still recovers: $1.61 against $1.98 for the best fixed schedule at $0.25/compile, with the same accuracy. Under a gradual drift (ramping over 2,000 calls) CUSUM detects it 283–1,184 calls into the ramp, still with no false alarm, and the same conclusion holds. A one-seed check with a LoRA student, whose compiles really take 10–13 minutes, confirms it with measured costs: $1.37 against $1.72 for compiling every 2,000 calls, at the same accuracy. See [REPORT.md](REPORT.md#drift-and-recovery-7000-call-stream-drift-at-call-3001). |

The separate Nova 2 Lite + Titan experiment used a pre-trained kNN student and 550 held-out queries. It avoided 148 LLM calls and answered two fewer queries correctly than its always-LLM baseline. This experiment used a different teacher, encoder, and evaluation protocol from the shared stream.

## Drift experiment: next steps

- Run more seeds of the LoRA check (one seed takes about 2.5 hours of CPU).
- Test repeated drifts (detector re-arming) and slower ramps under the expensive-compile setting.
- Try a stronger alarm response than a single compile, for example a second compile after more new labels.

## Repository guide

- [REPORT.md](REPORT.md) contains the methods, results, caveats, and reproduction notes for the completed experiments.
- [runs/tables.md](runs/tables.md) contains the experiment tables, and [figures/](figures/) contains the plots.
- [jit/runtime.py](jit/runtime.py) implements routing and recompilation. Its options for the drift experiments are all off by default: call- or label-count recompile triggers, holdout validation, audits, safe mode, and `fork()`. [jit/stream_demo.py](jit/stream_demo.py) runs the no-drift replay.
- [jit/drift.py](jit/drift.py) runs the drift experiments and plots them. [jit/cusum.py](jit/cusum.py) is the CUSUM drift detector. Results are in `runs/drift/s<seed>/`, and the five-seed tables are in `runs/drift/aggregate.md`.
- [jit/students.py](jit/students.py) and [jit/lora.py](jit/lora.py) implement the compile targets.

The repository includes the teacher cache. Local reproduction also needs the CLINC150 files and the BGE model or a generated embedding cache.
