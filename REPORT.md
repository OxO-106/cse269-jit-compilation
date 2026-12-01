# Just-in-Time AI Compilation on CLINC150: Report

*CSE 269 group project. Every number below comes from a file in `runs/`, and every experiment can be rerun from the cached teacher labels without API calls (see [Reproduce](#reproduce)).*

**Question.** Can an LLM-backed intent classifier learn from its own call history, serving more and more calls from a small compiled student, without losing accuracy — and can it notice and recover when the traffic changes?

**Answer in three lines.**
1. **Yes, and it pays off quickly.** On a 6,000-call stream the runtime matches always-LLM accuracy (92.6% vs 92.2%) with 38% of the LLM calls, and breaks even after about 290 calls.
2. **The best compile target depends on how many labels exist.** Escalate everything below about 100 labels, use kNN up to about 300, then an MLP head or logistic regression; LoRA gives the most savings when slow compiles are acceptable.
3. **Drift detection pays off only when compiles are expensive.** With cheap compiles, always recompile. With expensive compiles and a converged student, compiling only on a CUSUM alarm is the cheapest strategy that still recovers.

## TL;DR

- **The teacher labelled all 23,845 CLINC150 queries** (DeepSeek-V4.1-Flash economy on Volcengine), with 0 failed calls.
  - Accuracy against ground truth is **90.5% on test**: 90.4% in-scope; out-of-scope recall 90.5%, out-of-scope precision 83.0%.
  - Every query is in the cache, so the experiments below cost nothing to rerun.
  - The run used 51.5M input and 0.9M output tokens, which is **$12.17 at list price**. The account used a flat monthly plan, so this is a hypothetical pay-per-token cost.
- **Compile-target ladder** (5 seeds; LoRA 3 seeds), evaluated on all 5,500 test queries against ground truth:
  - **Small N is limited by label coverage, not by the model.** N=10 covers only 10 of 151 labels, so every target is about 5% accurate.
  - **Among the fast targets, the MLP head is best from N=100 to 1,000**: 34% at N=100, 57% at N=300, 77% at N=1,000.
  - **Logistic regression is best at N=3,000**: 84.7%.
  - **The semantic cache plateaus** at about 72%.
  - **The exact cache is useless** on held-out queries, which never repeat.
  - **LoRA is the most accurate from N=300 to 1,000** (57.5%, 78.7%) and close at 3,000 (83.7% vs 84.7% for logistic regression). It is also the best calibrated from N=100 (ECE 0.017–0.045), so its gate avoids the most LLM calls. The price is compile time: 13–15 minutes on this CPU at N≥1,000, against 11–29 s for logistic regression.
- **Calibration works after one fix.** With temperature scaling fitted on all out-of-fold examples (see [Calibration](#calibration-a-finding)), ECE is ≤ 0.10 at every N and ≤ 0.04 from N=300. Standard NLL temperature scaling gave ECE ≈ 0.3 at N=100.
- **The confidence gate pays off from about N=300.** The threshold τ is chosen on the val split, reweighted to the 18% out-of-scope share of real traffic, and then scored on test. Mean system accuracy stays within about 0.5 points of always-LLM while it avoids:
  - 21% of LLM calls at N=300 (kNN or MLP; 28% with LoRA)
  - 46–56% at N=1,000 (logistic regression or MLP; 64% with LoRA)
  - **68–73% at N=3,000** (MLP or logistic regression; 76% with LoRA)
  - Single seeds still slip past 0.5 points (up to 3 of 5 at N=3,000). Choosing τ on val *as is* (only 3% out of scope) overshoots: test accuracy falls 1.2–1.9 points at N=3,000. Picking τ on test is kept below only as an upper bound.
- **End-to-end runtime on a 6,000-call stream:**
  - Logistic regression at τ=0.8 reached **92.6% accuracy**, against 92.2% for always-LLM.
  - It made **38% of the LLM calls** and cost **$1.22 instead of $3.13**.
  - The break-even point is **N\* ≈ 290 calls**. Compile time is charged in that cost.
- **Drift and recovery** ([details](#drift-and-recovery-7000-call-stream-drift-at-call-3001)): 3 unseen domains plus out-of-scope traffic rising from 2% to 15%, at call 3,001 of 7,000.
  - The results below are over 5 seeds, each with different held-out domains.
  - A frozen student falls **28 ± 17 correct answers** (of 4,000) behind recompiling, and is worse in every seed. It confidently mislabels 0.5–6% of new-domain queries, depending on which domains are new.
  - CUSUM on student confidence **detects new domains in every run, after 27–87 calls**, with no false alarm in 5 × 4,000 no-drift calls. A sweep over its two settings shows they were not a lucky pick: a lower threshold gives false alarms in every no-drift stream, a higher one roughly doubles the delay, and accuracy barely changes.
  - Any recompilation recovers to always-LLM accuracy at **47–52% of its cost**.
  - The default label-count trigger is already a strong, implicitly drift-adaptive baseline, and a fixed interval does the same.
  - Adding the detector and its safe mode on top does not change accuracy measurably (p ≥ 0.15 on *both*) and costs $0.04–0.06 more. Without the safe mode it costs the same as the default.
  - In a fair comparison, where strategies differ only in *when* they recompile, starting to recompile at the CUSUM alarm matches always recompiling once drift happens.
  - When nothing alarms, waiting is worse: 22 ± 12 answers behind and $0.14 more with no drift, because the student is still improving.
  - With cheap compiles (about $0.001 each), always recompile.
  - **With expensive compiles and a converged student, compiling only on a CUSUM alarm is the cheapest strategy that still recovers.** At $0.25/compile it costs $1.61, against $1.98 for the cheapest fixed schedule, with the same accuracy. It is 15 answers ahead of freezing in every seed. See [expensive compiles](#when-compiles-are-expensive-and-the-student-has-stopped-improving).
- **Zero-shot Strands Decider is a very strong baseline.**
  - On a 350-query stratified test subset it scored **90.9%**. The LLM teacher scored 89.4% on the same queries, a difference well within noise (paired p = 0.42), so the two are about equally accurate.
  - It is well calibrated (ECE 0.054), and at τ=0.8 it answers 71% of queries itself with 98.4% accuracy.
  - The catch is speed: **about 12 s per query on this CPU**. The model README quotes about 62 ms on an H100.
  - This raises the question of what compiling is for; see [Discussion](#discussion-and-open-questions).

## What was built (all in `jit/`)

| File | What it does |
|---|---|
| `data.py` | Loads CLINC150 (plus variant) and defines the closed 151-member `Intent` type |
| `teacher.py` | The teacher `@ai_function` (DeepSeek on Volcengine) |
| `teacher_cache.py` | SQLite response cache plus a JSONL call log (query, label, model, prompt hash, cache hit, latency, tokens, cost, attempts, error) |
| `label_pool.py` | Labels whole splits through the cache, with concurrency and retries |
| `sanity.py` | Teacher-vs-ground-truth check on a stratified val sample |
| `embed.py` | Embeds every query once with bge-small-en-v1.5 (CPU, 42 s) and caches the vectors |
| `students.py` | Compile targets (exact cache, semantic cache, logistic regression, MLP head) and `Calibrated` temperature scaling |
| `lora.py` | LoRA target: rank-8 adapters on bge-small's attention plus a prototype-initialised cosine head, trained on CPU |
| `metrics.py` | Accuracy, ECE, risk–coverage/AURC, the gate, gated system metrics |
| `runtime.py` | **`JITFunction`**, the runtime: exact store → student if confident → else teacher (label stored) → recompile every k labels. Also `TeacherTable`, a free cache-only teacher for simulations |
| `ladder.py` | The compile-target ladder experiment |
| `stream_demo.py` | The runtime on a time-ordered stream, with cost accounting and N\* |
| `decider_baseline.py` | Zero-shot Strands Decider (v2 E2B, CPU) |
| `drift.py` | Drift experiments: domain split, drift injection, recompile strategies, aggregation over seeds, drift figures |
| `cusum.py` | One-sided CUSUM detector over escalation, low confidence and audit disagreement |
| `analyze.py`, `plots.py` | Tables (`runs/tables.md`) and figures (`figures/*.png`) |

There is no separate test suite; each module's `__main__` is a runnable smoke test.

## Setup details

- **Teacher:**
  - Model `deepseek-v4-1-flash-economy` at `https://ark.cn-beijing.volces.com/api/plan/v3`, with thinking disabled and temperature 0.
  - The prompt is the full label catalogue grouped by domain (about 2,160 input tokens) and the output is a typed `Intent`.
  - Median latency is about 2.1 s per call. Throughput with 12 concurrent calls was about 4.8 queries/s, with occasional rate limits that the client retries absorbed.
- **Prices:**
  - List price ¥1.6 / ¥6.4 per million input/output tokens (peak period), converted at 7.1 CNY/USD, which is about $0.00052 per call.
  - This is a hypothetical pay-per-token price. The account used a flat plan, so all cost comparisons use list price.
- **Training stream for the ladder:** the train split in a seeded random order. The first N queries, with *teacher* labels (never ground truth), train each target.
- **Evaluation:** the full test split (5,500 queries, 1,000 of them out of scope), scored against *ground truth*. Teacher agreement is also logged (`agree_teacher`).
- **Gated metrics:** the student answers if its calibrated confidence ≥ τ and it did not predict `oos`; otherwise the teacher's cached label is used.
- **Hardware:** no GPU was used anywhere.
  - The ladder, the no-drift stream and the Decider baseline ran on an i9-14900F CPU with 32 GB RAM. Compile times there were measured while other jobs (the Decider, LoRA) shared the CPU, so treat them as rough.
  - The drift experiments ran on a separate Mac, with re-computed BGE embeddings (see [Caveats](#caveats)).

## Results

### Accuracy vs training-set size

![accuracy](figures/accuracy_vs_n.png)

| N | labels seen | Exact cache | Semantic cache (kNN) | Logistic regression | MLP head | LoRA |
|---|---|---|---|---|---|---|
| 10 | 10 / 151 | 0.5% ± 0.0% | 4.7% ± 0.2% | 4.7% ± 0.3% | **4.8% ± 0.2%** | 4.6% ± 0.2% |
| 30 | 27 / 151 | 0.5% ± 0.0% | 12.6% ± 0.6% | 13.2% ± 3.5% | **13.3% ± 1.7%** | 12.6% ± 0.2% |
| 100 | 72 / 151 | 0.5% ± 0.0% | 30.3% ± 1.4% | 29.8% ± 3.9% | **34.0% ± 3.7%** | 32.8% ± 1.7% |
| 300 | 127 / 151 | 0.5% ± 0.0% | 51.6% ± 1.8% | 48.6% ± 3.1% | 57.2% ± 3.1% | **57.5% ± 1.2%** |
| 1000 | 150 / 151 | 0.5% ± 0.0% | 67.9% ± 0.4% | 76.7% ± 0.4% | 77.3% ± 0.6% | **78.7% ± 1.2%** |
| 3000 | 151 / 151 | 0.5% ± 0.0% | 71.5% ± 0.4% | **84.7% ± 0.3%** | 82.4% ± 0.3% | 83.7% ± 0.3% |

How to read the table:
- **Class coverage dominates up to N≈300.** The "labels seen" column is the ceiling.
  - At N=100, only 72 of the 151 labels have appeared, so queries for the other labels are always wrong.
  - All targets track each other closely until the labels are mostly covered (N≈300–1,000). Only after that does the choice of model matter.
- **LoRA and the MLP head win in the middle range** (100–1,000); LoRA leads from N=300.
- **Logistic regression wins at 3,000.** At that size it is also faster to compile than the MLP.
- **kNN saturates.** One nearest-neighbour similarity per class cannot separate confusable intents (`distance`/`directions`, `reminder`/`reminder_update`).

![coverage](figures/class_coverage.png)

### Calibration (a finding)

![ece](figures/ece_vs_n.png)

The first ladder run used standard temperature scaling: NLL fitted on cross-validated logits. Its partial results are kept in `runs/ladder_nll_partial.jsonl`.

- **The problem:** an out-of-fold example whose label never appeared in that fold's training data has probability 0 under the student. NLL cannot score it, so it has to be dropped.
- **The effect:** the temperature is then fitted only on "known-label" queries. The deployed student meets many unknown labels, so at N=100 it came out badly overconfident (ECE about 0.30 for kNN, logistic regression and the MLP alike).
- **The fix:** keep the single temperature, but fit it by binary cross-entropy of top-label confidence against "was the answer correct", over *all* out-of-fold examples. This is exactly the quantity the gate thresholds.
- **The result:** ECE fell to 0.07–0.10 at N≤100 and 0.02–0.04 at N≥300. At small N the confidence drops low enough that the gate correctly refuses to serve.
- Code: `fit_temperature(objective="top_bce")` in `students.py`.

| N | Exact cache | Semantic cache (kNN) | Logistic regression | MLP head | LoRA |
|---|---|---|---|---|---|
| 10 | 0.001 | 0.096 | 0.088 | 0.096 | 0.125 |
| 30 | 0.001 | 0.093 | 0.102 | 0.095 | 0.103 |
| 100 | 0.001 | 0.070 | 0.079 | 0.089 | 0.045 |
| 300 | 0.001 | 0.040 | 0.038 | 0.028 | 0.039 |
| 1000 | 0.001 | 0.029 | 0.031 | 0.040 | 0.021 |
| 3000 | 0.001 | 0.029 | 0.024 | 0.029 | 0.017 |

### Confidence gate: how many LLM calls can be avoided?

![gate1000](figures/gate_tradeoff_n1000.png)

How the threshold is chosen matters as much as the target.

- **Procedure.** For each target, seed and N, τ is the threshold with the most val coverage whose val system accuracy is within 0.5 points of the teacher's val accuracy. Test is then scored at that τ. Val is never used for training or calibration.
- **The out-of-scope mismatch.** Val is only 3% out of scope (100 of 3,100), while test is 18% (1,000 of 5,500). Students are weakest on out-of-scope queries, so val alone makes aggressive thresholds look safe.
- **The fix is to reweight.** Score val as if 18% of it were out of scope (the deployment's expected share), using its in-scope and out-of-scope halves separately. With that, mean test accuracy stays within about 0.5 points of always-LLM for every target and N except logistic regression at N=3,000 (−0.6).
- **Seed-level noise remains.** On 3,100 val queries, 0.5 points is about 15 queries, so individual seeds miss by up to about 1 point.
- **Typical thresholds chosen.** 0.85–0.9 at N=300; 0.7–0.9 at N=1,000; and 0.5–0.8 at N=3,000, except kNN, which needs 0.85–0.95 throughout.

#### τ chosen on val, reweighted to 18% out of scope (recommended)

Per seed, τ is the threshold with the most val coverage whose val system accuracy stays within 0.5 points of the teacher's val accuracy; if none qualifies, always escalate. Cells: test LLM calls avoided / test system accuracy minus always-LLM, in points / seeds whose test drop exceeds 0.5 points.

| N | Exact cache | Semantic cache (kNN) | Logistic regression | MLP head | LoRA | best target (mean drop ≤ 0.5) |
|---|---|---|---|---|---|---|
| 10 | 0% / +0.0 / 0 of 5 | 0% / -0.1 / 0 of 5 | 0% / +0.0 / 0 of 5 | 0% / -0.0 / 0 of 5 | 1% / -0.0 / 0 of 3 | LoRA |
| 30 | 0% / +0.0 / 0 of 5 | 3% / -0.2 / 0 of 5 | 1% / -0.1 / 0 of 5 | 2% / -0.1 / 0 of 5 | 3% / -0.2 / 0 of 3 | LoRA |
| 100 | 0% / +0.0 / 0 of 5 | 8% / -0.3 / 2 of 5 | 4% / -0.4 / 1 of 5 | 7% / -0.3 / 0 of 5 | 10% / -0.2 / 0 of 3 | LoRA |
| 300 | 0% / +0.0 / 0 of 5 | 21% / -0.2 / 1 of 5 | 13% / -0.3 / 0 of 5 | 21% / -0.3 / 2 of 5 | 28% / -0.3 / 1 of 3 | LoRA |
| 1000 | 0% / +0.0 / 0 of 5 | 38% / -0.1 / 0 of 5 | 46% / -0.2 / 0 of 5 | 56% / -0.5 / 2 of 5 | 64% / +0.1 / 1 of 3 | LoRA |
| 3000 | 0% / +0.0 / 0 of 5 | 42% / +0.1 / 0 of 5 | 73% / -0.6 / 3 of 5 | 68% / -0.4 / 2 of 5 | 76% / -0.3 / 1 of 3 | LoRA |

#### τ chosen on val as is (3% out of scope)

Per seed, τ is the threshold with the most val coverage whose val system accuracy stays within 0.5 points of the teacher's val accuracy; if none qualifies, always escalate. Cells: test LLM calls avoided / test system accuracy minus always-LLM, in points / seeds whose test drop exceeds 0.5 points.

| N | Exact cache | Semantic cache (kNN) | Logistic regression | MLP head | LoRA | best target (mean drop ≤ 0.5) |
|---|---|---|---|---|---|---|
| 10 | 0% / +0.0 / 0 of 5 | 0% / -0.1 / 0 of 5 | 0% / +0.0 / 0 of 5 | 0% / -0.0 / 0 of 5 | 1% / -0.0 / 0 of 3 | LoRA |
| 30 | 0% / +0.0 / 0 of 5 | 3% / -0.1 / 0 of 5 | 1% / -0.1 / 0 of 5 | 2% / -0.1 / 0 of 5 | 3% / -0.2 / 0 of 3 | LoRA |
| 100 | 0% / +0.0 / 0 of 5 | 7% / -0.2 / 1 of 5 | 3% / -0.2 / 0 of 5 | 7% / -0.3 / 0 of 5 | 10% / -0.2 / 0 of 3 | LoRA |
| 300 | 0% / +0.0 / 0 of 5 | 21% / -0.3 / 1 of 5 | 13% / -0.3 / 0 of 5 | 21% / -0.3 / 2 of 5 | 26% / -0.1 / 0 of 3 | LoRA |
| 1000 | 0% / +0.0 / 0 of 5 | 43% / -0.4 / 1 of 5 | 46% / -0.2 / 0 of 5 | 62% / -1.2 / 5 of 5 | 67% / -0.3 / 1 of 3 | LoRA |
| 3000 | 0% / +0.0 / 0 of 5 | 53% / -0.4 / 1 of 5 | 76% / -1.2 / 5 of 5 | 75% / -1.9 / 5 of 5 | 81% / -1.9 / 3 of 3 | Semantic cache (kNN) |

#### Oracle: τ chosen on test (upper bound only)

Upper bound only: τ is picked per (target, N) by looking at test results. The val-chosen tables above are the honest numbers.

| N | Exact cache | Semantic cache (kNN) | Logistic regression | MLP head | LoRA | best target |
|---|---|---|---|---|---|---|
| 10 | 0% | 1% (τ=0.6) | 0% | 1% (τ=0.6) | 1% (τ=0.6) | LoRA |
| 30 | 0% | 2% (τ=0.5) | 1% (τ=0.6) | 2% (τ=0.5) | 3% (τ=0.6) | LoRA |
| 100 | 0% | 8% (τ=0.7) | 3% (τ=0.8) | 5% (τ=0.8) | 11% (τ=0.7) | LoRA |
| 300 | 0% | 22% (τ=0.85) | 13% (τ=0.85) | 23% (τ=0.85) | 28% (τ=0.8) | LoRA |
| 1000 | 0% | 44% (τ=0.85) | 50% (τ=0.8) | 56% (τ=0.85) | 67% (τ=0.7) | LoRA |
| 3000 | 0% | 50% (τ=0.85) | 70% (τ=0.7) | 66% (τ=0.8) | 76% (τ=0.6) | LoRA |

![risk-coverage](figures/risk_coverage.png)

### Out-of-scope handling

![oos](figures/oos_recall_vs_n.png)

| N | Exact cache | Semantic cache (kNN) | Logistic regression | MLP head | LoRA |
|---|---|---|---|---|---|
| 10 | 0% | 0% | 0% | 0% | 0% |
| 30 | 0% | 1% | 9% | 5% | 0% |
| 100 | 0% | 4% | 44% | 26% | 15% |
| 300 | 0% | 5% | 56% | 36% | 28% |
| 1000 | 0% | 10% | 66% | 47% | 42% |
| 3000 | 0% | 13% | 70% | 58% | 54% |

With the gate's escalate-oos rule, out-of-scope queries the student labels `oos` go to the teacher; the column `oos_served_wrong` in runs/ladder.jsonl is the share of true OOS queries the student answered with an in-scope label.

| N | Exact cache | Semantic cache (kNN) | Logistic regression | MLP head | LoRA |
|---|---|---|---|---|---|
| 10 (τ=0.8, OOS served wrong) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 30 (τ=0.8, OOS served wrong) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 100 (τ=0.8, OOS served wrong) | 0.0% | 0.1% | 0.2% | 0.1% | 0.1% |
| 300 (τ=0.8, OOS served wrong) | 0.0% | 1.5% | 0.5% | 1.7% | 1.0% |
| 1000 (τ=0.8, OOS served wrong) | 0.0% | 4.9% | 3.2% | 8.1% | 4.1% |
| 3000 (τ=0.8, OOS served wrong) | 0.0% | 5.8% | 5.5% | 7.5% | 5.0% |

- **The teacher's labels include `oos`, so the students learn it as a class.**
  - Logistic regression learns it best: 70% recall at N=3,000.
  - kNN learns it worst: 13% recall. Out-of-scope queries have no coherent "neighbourhood", so nearest-neighbour similarity can't pick them up.
- **The gate always escalates a predicted `oos`**, because the teacher is the authority on out-of-scope.
  - What remains is out-of-scope queries that the student confidently answers with an in-scope label.
  - At τ=0.8 that is 3–8% of out-of-scope queries at N≥1,000.
  - Raising τ to 0.9 lowers it, at some cost in coverage.

### Compile cost

![compile](figures/compile_time.png)

| N | Exact cache | Semantic cache (kNN) | Logistic regression | MLP head | LoRA |
|---|---|---|---|---|---|
| 10 | 0.0 | 0.0 | 0.8 | 7.5 | 56.8 |
| 30 | 0.0 | 0.0 | 0.2 | 6.0 | 55.5 |
| 100 | 0.0 | 0.0 | 0.7 | 8.4 | 106.1 |
| 300 | 0.0 | 0.1 | 1.7 | 13.9 | 284.7 |
| 1000 | 0.0 | 0.1 | 10.6 | 47.4 | 783.1 |
| 3000 | 0.0 | 0.2 | 28.5 | 109.0 | 912.9 |

### The runtime on a stream (6,000 calls, no drift)

![stream](figures/stream.png)

| target | τ | accuracy | always-LLM | LLM calls | cost (list) | always-LLM cost | N* | compile total |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.8 | 92.6% | 92.2% | 2283 (38%) | $1.22 | $3.13 | 289 | 103 s |
| Logistic regression | 0.9 | 92.6% | 92.2% | 2665 (44%) | $1.42 | $3.13 | 292 | 119 s |
| Semantic cache (kNN) | 0.8 | 91.7% | 92.2% | 2269 (38%) | $1.18 | $3.13 | 273 | 1 s |

- **Escalation falls fast:** from 100% to about 40% within 1,250 calls, then to about 30%.
- **Accuracy matches always-LLM, or slightly beats it.** The student sometimes corrects a teacher mistake.
- **N\* is about 290 calls**, roughly the first recompile after 250 teacher labels. After that the JIT system is cheaper and stays cheaper.
- **Costs and labels:** the stream uses *train* queries, so ground truth is available. The teacher is charged at list price per call, and compile time at an assumed $1/hour of CPU.

**How much do the assumed prices matter?** (`python -m jit.extras prices`; results in `runs/extras/prices.md`.) The stream was rerun once (it reproduced 2,283 teacher calls, 92.6% accuracy and N\* = 289), and its costs were recomputed with each price scaled:

| LLM price | CPU price | break-even N* (calls) | JIT cost | always-LLM cost | JIT / always-LLM |
|---|---|---|---|---|---|
| ×1 | ×1 | 289 | $1.21 | $3.13 | 39% |
| ×0.25 | ×1 | 311 | $0.32 | $0.78 | 41% |
| ×0.5 | ×1 | 292 | $0.62 | $1.56 | 39% |
| ×2 | ×1 | 273 | $2.40 | $6.26 | 38% |
| ×4 | ×1 | 140 | $4.78 | $12.52 | 38% |
| ×1 | ×10 | 376 | $1.41 | $3.13 | 45% |
| ×1 | ×100 | never | $3.40 | $3.13 | 109% |
| ×0.25 | ×10 | 1,056 | $0.52 | $0.78 | 66% |

- **The LLM price alone barely matters.** From a quarter to four times the list price, the JIT system costs 38–41% of always-LLM and breaks even within about 310 calls. The saving comes from avoided calls, and their share does not depend on price.
- **What matters is compute relative to LLM price.** At 10× the CPU price ($10/hour) it still saves 55%. At 100× it never breaks even, because 10 compiles then cost more than the calls they avoid. The drift results below make the same point about expensive compiles.
- So the conclusion holds for any realistic LLM price, as long as a compile costs much less than the LLM calls it saves.

### Drift and recovery (7,000-call stream, drift at call 3,001)

*Code: `jit/drift.py`, `jit/cusum.py`; results: `runs/drift/s<seed>/` and `runs/drift/aggregate.md`. The detailed tables and figures are seed 0; conclusions come from [five seeds](#five-seeds).*

**Setup.**

- **Warm-up, calls 1–3,000:** train-split queries from 7 domains, plus 2% out of scope. The runtime starts empty and runs with logistic regression, τ=0.8, the default trigger of one recompile per 250 new teacher labels, and 3% audits. It compiled 6 times, and the LLM share over its last 1,000 calls was 26%.
- **Drift, calls 3,001–7,000:** abrupt. The 3 held-out domains are `auto_and_commute`, `small_talk` and `work`, drawn with seed 0. Four conditions:
  - *none*: no change;
  - *new*: 30% of in-scope traffic comes from the 3 new domains (uniform traffic over all 10 domains);
  - *oos*: the out-of-scope share rises from 2% to 15%;
  - *both*: both changes at once.
- **Shared random numbers:** all conditions use the same draws, and every strategy continues from one copy of the warm-up state.
- **Out-of-scope pool:** train, val and test OOS queries merged, since train alone has only 250.
- **Strategies after the drift point:**
  - *frozen*: no recompiles.
  - *fixed*: a recompile every 500 calls.
  - *labels*: the runtime default, a recompile every 250 new teacher labels.
  - *cusum*: frozen until the detector alarms. Then safe mode (all calls to the LLM) for 250 calls, a recompile, and a recompile every 250 new labels until one no longer lowers the LLM share by 2 points. Then the detector takes a new 500-call reference and re-arms.
  - *oracle*: the same recovery, started at the true drift point.
  - *labels_cusum*: the default trigger keeps running, and the detector adds the alarm, safe mode and the immediate recompile.
  - *\*_val*: holdout validation (below).
- **CUSUM detector:** one-sided, with k=0.25σ and h=20, both fixed before any run. It watches three runtime signals: escalation (0/1), 1 − confidence, and audit disagreement. The reference is the last 1,000 warm-up calls. No ground truth is used except for scoring.
- **Costs:** the same list-price teacher cost and $1/hour of CPU for compiles as the no-drift stream.

![drift strategies](figures/drift_strategies.png)

**A frozen student under each shift** (calls 3,001–7,000)

| condition | LLM share | wrong student answers (share of all calls) | new-domain queries sent to LLM | new-domain queries answered wrong by the student | errors vs always-LLM |
|---|---|---|---|---|---|
| none | 24% | 1.9% | – | – | −28 |
| new | 45% | 3.3% | 93% | **6.9%** | **+61** |
| oos | 34% | 2.1% | – | – | −14 |
| both | 52% | 3.0% | 94% | **6.3%** | **+56** |

- **New domains are what hurts.**
  - The frozen student sends 93–94% of new-domain queries to the LLM, which is the safe reaction.
  - It answers the other 6–7% itself, and nearly all of those answers are wrong: confidently mapped to an intent it has seen.
  - That costs about 60 correct answers over 4,000 calls (1.5 points).
- **More out-of-scope traffic only costs money.** The gate escalates every predicted `oos` (97% of OOS queries reach the LLM), so accuracy holds while the LLM share rises from 24% to 34%.

![frozen](figures/drift_frozen.png)

**Detection** (CUSUM alone; the first alarm after the drift point)

| condition | delay (calls) | signal that fired |
|---|---|---|
| none | no alarm in 4,000 calls | – |
| new | **54** | low confidence |
| oos | 959 | escalation |
| both | **59** | low confidence |

- **The confidence signal catches new domains within about 60 calls.** By then only about 15 new-domain queries have arrived.
- **No false alarm on the 4,000-call no-drift control.**
- **The OOS-only shift is detected late**, through the escalation rate. That is acceptable: the gate already sends that traffic to the LLM.
- **Audits never fired first.** They sample only queries the student answers itself, and 3% of those is too few to beat the confidence signal.

**Strategies under *both*** (calls 3,001–7,000; always-LLM: 92.6%, $2.09)

| strategy | accuracy | errors vs always-LLM: all / first 1,000 calls | LLM share | new domains: to LLM / answered wrong | compiles | cost |
|---|---|---|---|---|---|---|
| frozen | 91.2% | +56 / +15 | 52% | 94% / 6.3% | 0 | $1.08 |
| fixed (every 500 calls) | 92.6% | +2 / +8 | 46% | 60% / 1.9% | 8 | $0.96 |
| labels (default) | 92.6% | −1 / +7 | 46% | 59% / 1.7% | 7 | **$0.96** |
| cusum | 92.3% | +11 / +3 | 52% | 78% / 2.2% | 2 | $1.09 |
| oracle | 92.2% | +17 / +6 | 52% | 77% / 2.5% | 2 | $1.08 |
| **labels_cusum** | 92.6% | **−1 / +3** | 48% | 60% / **1.4%** | 8 | $1.00 |
| labels_val | 92.5% | +5 / +8 | 47% | 65% / 1.8% | 7 (1 rejected) | $1.00 |
| cusum_val | 92.1% | +19 / +3 | 56% | 93% / 3.0% | 2 (1 rejected) | $1.18 |

The other conditions (errors vs always-LLM / cost):

| condition | labels | cusum | labels_cusum |
|---|---|---|---|
| new | +6 / $0.65 | −15 / $0.72 | −18 / $0.72 |
| oos | −20 / $0.79 | −15 / $0.84 | −16 / $0.93 |
| none | −35 / $0.47 | −28 / $0.51 (no alarm) | −35 / $0.47 (no alarm) |

![drift cost](figures/drift_cost.png)

The tables above are seed 0. Seed 0 turned out to be the run where freezing hurt most. Conclusions are drawn from the five-seed results below.

#### Five seeds

Seeds 0–4 each draw a different set of 3 held-out domains: {work, small_talk, auto_and_commute}, {banking, credit_cards, kitchen_and_dining}, {auto_and_commute, banking, utility}, {credit_cards, home, utility}, {banking, home, kitchen_and_dining}. Each seed also has its own stream order. Full tables are in `runs/drift/aggregate.md`.

**Under *both***, mean ± sd over 5 seeds (always-LLM: 92.6%, $2.09):

| strategy | accuracy | errors vs always-LLM: all / first 1,000 calls | LLM share | new domains: to LLM / answered wrong | compiles | cost |
|---|---|---|---|---|---|---|
| frozen | 91.9 ± 0.5% | +17 ± 24 / +3 ± 8 | 55% | 97% / 3.0 ± 2.2% | 0 | $1.15 |
| fixed | 92.6 ± 0.4% | −10 ± 13 / +1 ± 7 | 47% | 60% / 1.7% | 8 | $0.99 |
| labels (default) | 92.6 ± 0.4% | −12 ± 14 / +0 ± 7 | 47% | 60% / 1.7% | 7.4 | **$0.99** |
| cusum | 92.6 ± 0.4% | −10 ± 16 / −2 ± 5 | 51% | 67 ± 7% / 1.6% | 4.0 | $1.07 |
| oracle | 92.5 ± 0.3% | −8 ± 15 / +1 ± 6 | 52% | 71 ± 9% / 1.8% | 3.4 | $1.08 |
| labels_cusum | 92.6 ± 0.4% | −12 ± 13 / **−2 ± 5** | 49% | 59% / **1.5%** | 8.2 | $1.03 |
| labels_val | 92.5 ± 0.3% | −7 ± 12 / +1 ± 7 | 48% | 66% / 1.5% | 7.6 | $1.02 |
| labels_cusum_nosafe | 92.6 ± 0.4% | −12 ± 13 / −1 ± 5 | 47% | 60% / 1.5% | 8.2 | $0.99 |
| cusum_nosafe | 92.5 ± 0.3% | −7 ± 14 / −1 ± 6 | 54% | 86 ± 7% / 1.4% | 2.2 | $1.13 |

`*_nosafe`: on an alarm, recompile at once and keep serving from the student. There is no 250-call safe mode.

**Detection** (CUSUM, 5 seeds):

| condition | seeds with an alarm | delay, mean (range) |
|---|---|---|
| none | **0/5** (no false alarm in 5 × 4,000 calls) | – |
| new | 5/5 | 57 (35–83) calls |
| both | 5/5 | 53 (27–87) calls |
| oos | 4/5 | 757 (373–959) calls |

**Paired differences**: a − b on the same seed and stream, mean ± sd, with the number of seeds where a is better.

| a − b | condition | errors vs always-LLM | first 1,000 calls | new domains answered wrong | cost |
|---|---|---|---|---|---|
| frozen − labels | both | +28 ± 17 (0/5) | +3 ± 5 (2/5) | +1.3 ± 2.1% (1/5) | +$0.17 (0/5) |
| fixed − labels | both | +1 ± 2 (1/5) | +1 ± 1 (1/5) | +0.1 ± 0.2% (1/5) | $0.00 |
| labels_cusum − labels | both | −1 ± 4 (1/5) | −2 ± 3 (4/5) | −0.1 ± 0.3% (3/5) | +$0.04 (0/5) |
| labels_cusum − labels | new | −7 ± 9 (**5/5**) | −4 ± 3 (**5/5**) | −0.5 ± 0.9% (4/5) | +$0.06 (0/5) |
| cusum − labels | both | +2 ± 7 (2/5) | −2 ± 3 (4/5) | −0.1 ± 0.3% (4/5) | +$0.08 (0/5) |
| oracle − cusum | both | +2 ± 5 (1/5) | +2 ± 2 (0/5) | +0.2 ± 0.2% (0/5) | +$0.01 (4/5) |
| labels_val − labels | both | +5 ± 2 (0/5) | +0 ± 1 (2/5) | −0.1 ± 0.2% (3/5) | +$0.03 (0/5) |
| labels_cusum_nosafe − labels_cusum | both | +1 ± 4 (2/5) | +1 ± 2 (2/5) | 0.0 ± 0.3% (1/5) | −$0.04 (5/5) |
| labels_cusum_nosafe − labels_cusum | new | +5 ± 9 (1/5) | +2 ± 2 (1/5) | +0.3 ± 0.4% (1/5) | −$0.05 (5/5) |
| cusum_nosafe − cusum | both | +3 ± 6 (2/5) | +1 ± 2 (2/5) | −0.2 ± 0.6% (2/5) | +$0.07 (1/5) |

**Findings** (5 seeds):

- **Recompiling after drift matters; freezing loses in every seed.**
  - The frozen student is 28 ± 17 correct answers behind the default trigger over 4,000 calls (0/5 seeds better) and costs $0.17 more.
  - How much freezing hurts depends on which domains are new. Under *both*, the new-domain confident-error rate ranges from 0.5% (seed 1: banking, credit cards, kitchen) to 6.3% (seed 0); seed 0 is the worst case.
  - Every recompiling strategy ends at always-LLM accuracy (92.5–92.6%) at 47–52% of its cost.
- **CUSUM on student confidence is a reliable detector.**
  - It alarmed in 10/10 runs with new domains, after 27–87 calls.
  - It never alarmed in the 5 no-drift controls.
  - An OOS-only rise is caught late, if at all (4/5, after 373–959 calls), through the escalation rate. That is acceptable, because the gate already escalates predicted `oos`.
- **The default label-count trigger is a strong baseline, and the fixed interval is the same in practice.**
  - The two differ by about 1 answer and $0.00.
  - The label trigger's recompile interval shrinks after the drift on its own, because more calls escalate.
- **Detection does not measurably change accuracy here.**
  - Adding the detector and its safe mode to the default trigger (`labels_cusum` − `labels`) gives −2 ± 3 errors in the first 1,000 calls on *both*. That is a paired t-test p = 0.15 and a sign test p = 0.38, which is indistinguishable from zero.
  - On *new* it gives −4 ± 3, with p = 0.03, which does not survive correction for the number of comparisons made here.
  - What is measurable is the price: +$0.04–0.06 in every seed.
  - The gain has a ceiling by construction. A 250-call safe mode can only replace the student's answers on about 110 calls, and the student is wrong on only a handful of them. Its high-confidence answers on old domains are often *more* accurate than the teacher's.
- **The safe mode is not worth its cost when a continuous trigger is running.**
  - Removing it (`labels_cusum_nosafe`) saves $0.04–0.05 in every seed.
  - It changes errors by +1 ± 4 on *both* and +5 ± 9 on *new*, again indistinguishable from zero.
  - Without the safe mode, `labels_cusum_nosafe` is essentially the default trigger plus one extra compile at the alarm ($0.99 against $0.99).
  - The detector's value in this setting is knowing *that* and *when* the traffic changed, not accuracy or cost.
- **Recompiling only during detector-triggered recovery (`cusum`) is a weaker design.** *This comparison is confounded by design choices; see [the fair comparison](#a-fair-comparison-strategies-that-differ-only-in-when-they-recompile) below.*
  - It matches the errors but costs +$0.08 (0/5 seeds cheaper). The cost has two halves:
    - the safe mode, about $0.04, which is what `labels_cusum` pays over `labels`;
    - a recovery that stops while new-domain queries still go to the LLM 67% of the time, against 60% for continuous triggers. It made 4.0 compiles against 7.4.
  - The stopping rule compares 250-call escalation rates, which carry about 3 points of noise against a 2-point threshold.
  - Without the safe mode (`cusum_nosafe`) it is worse, not better: +$0.07 more on *both*. Its first recompile, at the alarm, sees only a few dozen new-domain labels, so the next measured gain looks small and recovery stops after about 2 compiles. New-domain queries still go to the LLM 86% of the time.
  - Under *cusum*, then, the safe mode was doing a useful job: it collected 250 labels before the first recompile. A continuous trigger does that job better.
  - Keep a continuous trigger and add the detector on top.
- **Knowing the exact drift time (oracle) does not help.** It is no better than CUSUM in any seed. A ~50-call detection delay is small next to the ~500 calls needed to collect useful new-domain labels.
- **Holdout validation was slightly harmful here**: +5 ± 2 errors (worse in 5/5 seeds) and +$0.03.
  - It moves 20% of new labels out of training, which slows recovery.
  - No compile in these runs was bad enough for the check to pay off.

#### CUSUM sensitivity: were k and h lucky?

k = 0.25σ and h = 20 were set once, before any run. To check that they were not a lucky choice, the *cusum* strategy of the main suite was rerun over a grid of k ∈ {0.25, 0.5} and h ∈ {5, 10, 20, 40}, with 5 seeds and all four conditions each (`python -m jit.drift --suite main --only cusum --k K --h H --out runs/drift_cusum_sweep/k<K>_h<H>`, then `python -m jit.extras sweep`; table in `runs/extras/cusum_sweep.md`). The default row was rerun too, because these runs use embeddings recomputed on a different machine; it reproduces the detection delays above (53 calls on *both*, 27–87).

| k (σ) | h | runs with a false alarm, *none* | *new*: alarms / delay mean (range) | *both*: alarms / delay | *oos*: alarms / delay | errors vs always-LLM, *both* | cost, *both* |
|---|---|---|---|---|---|---|---|
| 0.25 | 5 | 5/5 | 5/5 / 12 (4–23) | 5/5 / 10 (4–19) | 5/5 / 70 (19–144) | −12 | $1.13 |
| 0.25 | 10 | 5/5 | 5/5 / 32 (10–53) | 5/5 / 21 (10–43) | 5/5 / 219 (76–649) | −12 | $1.12 |
| **0.25** | **20** | **0/5** | 5/5 / 55 (27–83) | 5/5 / 53 (27–87) | 5/5 / 742 (332–1,316) | −11 | $1.07 |
| 0.25 | 40 | 0/5 | 5/5 / 127 (72–186) | 5/5 / 101 (56–176) | 1/5 / 1,041 | −13 | $1.06 |
| 0.5 | 5 | 5/5 | 5/5 / 18 (8–37) | 5/5 / 12 (8–19) | 5/5 / 147 (45–366) | −9 | $1.11 |
| 0.5 | 10 | 0/5 | 5/5 / 51 (19–80) | 5/5 / 38 (19–55) | 5/5 / 687 (376–960) | −12 | $1.09 |
| 0.5 | 20 | 0/5 | 5/5 / 141 (60–195) | 5/5 / 103 (35–214) | 0/5 | −11 | $1.05 |
| 0.5 | 40 | 0/5 | 5/5 / 1,289 (216–2,857) | 5/5 / 286 (95–598) | 0/5 | −11 | $1.06 |

- **The trade-off is the usual one, and the default sits at its knee.** Every setting with a smaller threshold than the default (h = 5 or 10 at k = 0.25, h = 5 at k = 0.5) raises a false alarm in all 5 no-drift streams. Every setting with a larger one is slower: doubling h to 40 roughly doubles the delay (101 against 53 calls on *both*).
- **One other setting is as good:** k = 0.5, h = 10 also has no false alarm and is a little faster on *both* (38 against 53 calls), about the same on *new*. The choice of k and h was therefore not lucky, but it was not optimal either.
- **New domains are detected by every setting**, in 5/5 runs. Only the OOS-only shift depends on the setting: slow settings miss it, which is acceptable for the reason given above.
- **Accuracy and cost hardly depend on the setting** (−9 to −13 errors, $1.05–1.13 on *both*). False alarms cost money (the safe mode sends 250 calls to the LLM), not accuracy. The conclusions above do not depend on k and h.

#### A fair comparison: strategies that differ only in when they recompile

The `cusum` strategy above differed from `labels` in three ways at once: when it starts recompiling, a 250-call safe mode, and a rule that stops recompiling once recovery looks done. Its higher cost therefore cannot be attributed to detection. The comparison was confounded by those design choices.

This suite (`python -m jit.drift --suite uniform`, results in `runs/drift_uniform/`) removes the confound:

- No strategy uses a safe mode.
- Once a strategy recompiles, it recompiles every 250 new teacher labels and never stops.
- The only difference between strategies is *when* recompiling happens.
- The strategies diverge at call 2,000, not at the drift point. Otherwise `cusum` would differ from `labels` only in the ~50 calls before its alarm. This gives 1,000 stable calls before the drift at 3,001.
- The detector's reference window is calls 1,001–2,000.

The five strategies:

- `frozen`: no compiles after call 2,000;
- `labels`: always compile;
- `fixed`: compile every 500 calls;
- `cusum`: start compiling at the first alarm;
- `oracle`: start compiling at the drift point.

Results are over 5 seeds, calls 3,001–7,000.

| condition | strategy | accuracy | errors vs always-LLM | LLM share | compiles | cost after drift | total cost (calls 2,001–7,000) |
|---|---|---|---|---|---|---|---|
| both | frozen | 91.9% | +17 | 58% | 0 | $1.20 | $1.37 |
| both | labels | 92.6% | −13 | 47% | 7.4 | $0.99 | $1.14 |
| both | fixed | 92.6% | −10 | 47% | 8.0 | $0.99 | $1.14 |
| both | cusum | 92.6% | −10 | 47% | 8.0 | $0.99 | $1.15 |
| both | oracle | 92.5% | −8 | 47% | 8.0 | $0.98 | $1.14 |
| new | labels | 92.7% | −15 | 32% | 5.2 | $0.68 | $0.84 |
| new | cusum | 92.8% | −18 | 33% | 5.6 | $0.69 | $0.85 |
| oos | labels | 92.6% | −25 | 38% | 6.4 | $0.81 | $0.96 |
| oos | cusum (no alarm in 5/5) | 92.1% | −8 | 40% | 0 | $0.84 | $1.00 |
| none | labels | 92.9% | −38 | 24% | 4.0 | $0.51 | $0.66 |
| none | cusum (no alarm in 5/5) | 92.4% | −16 | 31% | 0 | $0.65 | $0.82 |

Paired differences against `labels` (same seed and stream), errors vs always-LLM / cost after drift, with the number of seeds where the strategy is better:

| strategy | both | new | oos | none |
|---|---|---|---|---|
| cusum | +2 ± 3 (1/5) / +$0.00 | −3 ± 8 (2/5) / +$0.00 | +17 ± 12 (0/5) / +$0.03 | +22 ± 12 (0/5) / +$0.14 (0/5) |
| oracle | +5 ± 3 (0/5) / −$0.01 | 0 ± 7 (3/5) / $0.00 | +2 ± 5 (1/5) / −$0.01 | −1 ± 9 (2/5) / $0.00 |
| fixed | +3 ± 4 (1/5) / $0.00 | −1 ± 3 (2/5) / $0.00 | +1 ± 3 (2/5) / $0.00 | 0 ± 4 (3/5) / −$0.01 |

**Findings.**

- **Once recompiling has started, when it started barely matters.**
  - With new domains, `cusum`, `oracle`, `fixed` and `labels` end within a few answers of each other at the same cost.
  - The detector alarmed in all 10 runs with new domains, after 37–148 calls. That is slower than in the main suite, because the reference window comes from earlier, less stable calls.
- **Waiting for an alarm loses when nothing alarms.** With no drift, or with only more out-of-scope traffic (no alarm in 5/5 runs), `cusum` stays frozen for 5,000 calls.
  - With no drift it is 22 ± 12 answers behind `labels` and $0.14 more expensive, in every seed.
  - The student at call 2,000 is still improving. Continued recompiling keeps lowering the LLM share (24% against 31%), and each compile costs about $0.001.
- **Skipping compiles saves almost nothing here.** Before the drift, `labels` compiled once and spent *less* than the frozen student ($0.152 against $0.161), because the better student escalates less.
- **Conclusion for cheap compile targets: always recompile.** Detection-triggered recompilation can only pay off when compiles are expensive enough to outweigh the value of continued learning. Two settings would show that: an expensive target such as LoRA, and a student that has stopped improving.

**What our design choices did to these results:**

- **The divergence point (call 2,000) favours always recompiling.** It was chosen without tuning. At that point the student has only about 1,270 labels and is still improving. With a later divergence point and a more converged student, the cost of staying frozen when nothing happens would be smaller.
- **The detector's reference window is earlier** (calls 1,001–2,000) than in the main suite. That made it slower to alarm (77 against 53 calls on *both*) and blind to the OOS-only shift (0/5 against 4/5).
- **Compile cost is charged at real CPU time for logistic regression**, about $0.001 per compile. Under a more expensive target, the ranking could change.

#### When compiles are expensive and the student has stopped improving

`python -m jit.drift --suite expensive`; results are in `runs/drift_expensive/`.

**Setup.**

- Warm-up is 6,000 calls. The strategies diverge at call 4,000 and the drift is at call 6,001, so the student is close to converged.
- In the no-drift condition, freezing at call 4,000 costs only about 2 answers out of 4,000 against recompiling.
- The student is still logistic regression. Only the *price* of a compile changes. Costs are computed at $0.001, $0.05, $0.25 and $1 per compile. $0.25 is about 15 minutes of a $1/hour GPU, or about 480 LLM calls.
- No safe mode, and no stopping rule.
- *+ alarm* means: after the first CUSUM alarm, compile once 250 new teacher labels have arrived. The CUSUM reference is calls 3,001–4,000, and the detector is not re-armed.
- The strategies differ only in when they compile:
  - `frozen`;
  - `labels`: every 250 new labels;
  - `fixed N`: every N calls, for N = 500, 1,000 and 2,000;
  - `fixed N + alarm`;
  - `alarm_only`: no compiles except the one after the alarm.
- 5 seeds.

**Total cost from call 4,001 to call 10,000** (always-LLM: $3.13), and accuracy after the drift under *both*:

| strategy | errors vs always-LLM after drift | compiles | $0.001/compile | $0.05 | $0.25 | $1 |
|---|---|---|---|---|---|---|
| frozen | +6 | 0 | $1.37 | $1.37 | $1.37 | $1.37 |
| labels | −18 | 8.8 | $1.19 | $1.62 | $3.38 | $9.98 |
| fixed 500 | −16 | 12 | $1.19 | $1.78 | $4.18 | $13.18 |
| fixed 1000 | −16 | 6 | $1.20 | $1.50 | $2.70 | $7.20 |
| fixed 2000 | −9 | 3 | $1.23 | $1.38 | $1.98 | $4.23 |
| fixed 2000 + alarm | −11 | 3 | $1.25 | $1.40 | $2.00 | $4.25 |
| **alarm_only** | −10 | 1 | $1.36 | $1.41 | **$1.61** | **$2.36** |

Paired over 5 seeds:

- **`alarm_only` against `frozen`**: 15 ± 4 more correct answers after the drift, in 5/5 seeds on both *both* and *new*. With no drift, it is identical to `frozen`: no false alarm and no compile.
- **`alarm_only` against `fixed 2000`**: the same accuracy over the whole period (−1 ± 8 on *both*, +1 ± 4 on *new*), with 2 fewer compiles. It is $0.12–0.13 more in LLM calls, because its single compile leaves 83–91% of new-domain queries going to the LLM.
- **Adding the alarm to a fixed schedule** changes almost nothing. The alarm compile replaces a scheduled one, so the compile count is the same.
  - For N = 2,000 it gives about 2 fewer errors in the first 1,000 calls (4/5 seeds), and the new-domain error rate falls by 0.4–0.5 points (4–5/5 seeds).
  - For N = 500 and 1,000 there is no effect.
- **Detection:** the detector alarmed in all 10 runs with new domains, after 9–103 calls, with no false alarm in 5 × 6,000 no-drift calls.

**How the fixed interval N matters** (errors vs always-LLM after the drift; lower is better):

| | N = 500 | N = 1,000 | N = 2,000 |
|---|---|---|---|
| *both* | −16 | −16 | −9 |
| *new* | −28 | −29 | −18 |
| new-domain queries sent to the LLM (*both*) | 62% | 64% | 71% |
| compiles from call 4,001 | 12 | 6 | 3 |

- **500 and 1,000 are the same.** The per-seed difference changes sign (*both*: +9, 0, −6, −5, +2).
- **2,000 is worse than 1,000.** It has more errors in 5/5 seeds on *both* (+4 to +12) and in 4/5 on *new*. The first compile after the drift comes later, and new labels are learned more slowly.
- **So below about 1,000, a smaller N only adds compiles; above it, N starts to cost accuracy.** With cheap compiles the small N wins; at $0.25/compile N = 2,000 is cheapest ($1.98 against $2.70 and $4.18), at about 7 answers. `alarm_only` sits past N = 2,000 on this trade-off: about the same accuracy, one compile, and timed just after the drift.
- Only three values were tested, and only with a converged student. The main suite used N = 500 only.

![compile price](figures/compile_price.png)

*Total cost from call 4,001 to 10,000 under* both*, as a function of what one compile costs (lines: logistic-regression student, mean over 5 seeds; points: the one-seed LoRA check, with measured compile time). Made by `python -m jit.extras figure`; the values are in `runs/extras/compile_price.md`.*

**Findings.**

- **This is where detection pays off.** Once a compile costs more than about $0.06 and the student has converged, compiling only on an alarm is the cheapest strategy that still recovers accuracy:
  - at $0.25/compile: $1.61, against $1.98 for the cheapest fixed schedule and $3.38 for `labels`;
  - at $1/compile: $2.36, against $4.23 and $9.98.
- **`frozen` is cheaper still, but it loses about 15 answers after a drift** in every seed.
- **With cheap compiles the ranking reverses.** `alarm_only` is then the most expensive recovering strategy, because one compile does not cover the new domains well.
- **So the answer to "drift-triggered or fixed-interval?" depends on two things:** the price of a compile against an LLM call, and whether the student is still improving. With cheap compiles or a still-learning student, compile continuously. With expensive compiles and a converged student, compile on detection.

**What our design choices did to these results:**

- **The compile prices are assumed.** `alarm_only` beats `fixed 2000` once a compile costs more than about $0.06. That break-even, not any single price, is the result.
- **The alarm response is a single compile, chosen to match the `fixed N + alarm` response.** This limits recovery: new-domain queries still go to the LLM 83–91% of the time. A second compile after more labels would probably recover more, at one more compile's price.
- **The setup has one abrupt drift and no re-arming.** Repeated drift is not tested; gradual drift is in the next section.
- **"Converged" means the student at call 4,000 under this traffic.** The no-drift control confirms that freezing then costs only about 2 answers.

#### Gradual drift

`python -m jit.drift --suite gradual`; results are in `runs/drift_gradual/`.

**Setup.** Identical to the expensive-compile suite (same seeds, strategies, fork at call 4,000, and alarm response), with one change: the drift ramps up linearly over calls 6,001–8,000 instead of jumping at call 6,001. The new-domain share rises from 0 to 30% and out-of-scope traffic from 2% to 15%; calls 8,001–10,000 are fully drifted. The stream before call 6,001 is the same, so the no-drift condition was not rerun. Only *both* and *new* were run.

**Results** (*both*, 5 seeds; errors vs always-LLM from call 6,001):

| strategy | errors | new-domain queries to the LLM | compiles | total cost at $0.25/compile | at $1 |
|---|---|---|---|---|---|
| frozen | −8 | 97% | 0 | $1.23 | $1.23 |
| labels | −23 | 70% | 8.2 | $3.15 | $9.30 |
| fixed 1000 | −24 | 73% | 6 | $2.61 | $7.11 |
| fixed 2000 | −20 | 80% | 3 | $1.89 | $4.14 |
| **alarm_only** | −20 | 92% | 1 | **$1.46** | **$2.21** |

- **Detection is much slower.** Every run still alarmed, with no false alarm, but 283–994 calls into the ramp on *both* and 394–1,184 on *new* (abrupt: 9–103). At the alarm, new domains were only 4–18% of traffic. The low-confidence signal fired first in 9 of 10 runs.
- **`alarm_only` still recovers.** Against `frozen` it is 12 ± 4 (*both*) and 13 ± 1 (*new*) answers ahead, in 5/5 seeds (abrupt: 15). Its single compile came 1,039–1,764 calls into the ramp, before the drift was complete.
- **Against `fixed 2000` it has the same accuracy** (+0 ± 8 on *both*, +0 ± 4 on *new*), with 2 fewer compiles and $0.06 more in LLM calls (0/5 seeds cheaper). Break-even falls to about $0.03 per compile (abrupt: about $0.06). Above it, `alarm_only` is again the cheapest recovering strategy.
- **The fixed-interval ranking holds:** N = 500 and 1,000 are the same; N = 2,000 is about 4 answers behind 1,000.
- **Adding the alarm to a fixed schedule still changes nothing** (−2 to +2 answers, no consistent sign).

**What this means.** A gradual drift makes CUSUM slower but not useless: it still fires on every drifted stream and the conclusion from the abrupt case holds. The default label-count trigger does not react faster here either; it simply never stops compiling.

**What our design choices did to these results:**

- **We expected an early alarm to hurt `alarm_only`,** because its one compile would come before most new-domain labels exist. It did not hurt much: the alarm came late enough that the compile saw 15–26% new-domain traffic. A slower ramp (or a smaller h) would make the alarm earlier relative to the drift and could break this; only one ramp length (2,000 calls) was tested.
- **The absolute error numbers are not comparable with the abrupt suite**, because less traffic is drifted during the ramp. Compare strategies within a suite.
- **No re-arming** is a larger limitation here than in the abrupt case: a ramp that kept going after the compile would get no further response.

#### Check with a LoRA student (1 seed)

`python -m jit.drift --suite lora --seeds 0`; results are in `runs/drift_lora/s0/`.

**Setup.** The expensive-compile suite (abrupt drift at call 6,001, fork at call 4,000, τ = 0.8, same alarm response) with one change: the student is LoRA instead of logistic regression, so compiles are really expensive and their **measured** CPU time is charged at $1/hour instead of an assumed price. Temperature uses 3 cross-fitting folds, as in the ladder. Four runs: `frozen`, `fixed 2000` and `alarm_only` under *both*, and `alarm_only` under *none* (with no alarm it is identical to `frozen`). Seed 0 only.

**Results** (calls 4,001–10,000; always-LLM: $3.13):

| strategy | errors vs always-LLM after drift | new-domain queries to the LLM | new-domain answers wrong | compiles | LLM cost | total cost |
|---|---|---|---|---|---|---|
| frozen | +38 | 94% | 5.7% | 0 | $1.27 | $1.27 |
| fixed 2000 | +10 | 68% | 2.8% | 3 | $1.19 | $1.72 |
| **alarm_only** | +9 | 66% | 3.5% | 1 | $1.16 | **$1.37** |

- **Compiles cost 10–13 minutes each** ($0.17–0.21) at 1,000–3,600 labels, against about $0.001 for logistic regression. This is well above the break-even of about $0.06.
- **Detection:** the alarm came 10 calls after the drift, and there was no false alarm in 6,000 no-drift calls.
- **`alarm_only` has the same accuracy as `fixed 2000` and is the cheapest strategy that recovers**: $1.37 against $1.72. This confirms the logistic-regression result with real compile costs.
- **Freezing a LoRA student is much worse than freezing logistic regression:** 38 errors more than always-LLM (logistic regression: +6). The frozen LoRA student serves 5.7% of new-domain queries with a wrong label, so it is confidently wrong on domains it has never seen. `alarm_only` gets 29 more answers right than `frozen`.
- **One LoRA compile recovers much more than one logistic-regression compile:** after it, 66% of new-domain queries still go to the LLM (logistic regression: 83–91%). So `alarm_only` is also no more expensive in LLM calls than `fixed 2000` here; its compile comes about 500 calls after the drift, while the first scheduled compile comes at the drift point, before any new-domain labels.

**What our design choices did to these results:**

- **One seed.** Accuracy differences of a few answers cannot be separated from noise; only the large gaps (frozen vs. the others, and the compile cost) are reliable.
- **τ = 0.8 was kept from logistic regression** so that only the target changes. The ladder chose 0.5–0.85 for LoRA at N = 300–3,000, so a lower τ might serve more, and serve more wrong.
- **`fixed 2000` compiled at the drift point (call 6,000) by coincidence of the schedule.** A different phase would move its first post-drift compile, which helps or hurts it by a few answers.
- **The last `fixed 2000` compile is at call 10,000** and does no work, but it is charged (as in the logistic-regression suite). Without it, `fixed 2000` costs $1.55, still more than `alarm_only`.
- **The Mac slept during the run**, so wall-clock times in the log are meaningless; compile times are measured with a clock that does not count sleep, and match a separate benchmark.

### Strands Decider, zero-shot

| metric (350-query stratified test subset) | Strands Decider, zero-shot | DeepSeek teacher |
|---|---|---|
| accuracy vs ground truth | **90.9%** | 89.4% |
| in-scope accuracy | 91.7% | – |
| OOS recall | 86% | – |
| ECE (top-label confidence) | 0.054 | – |
| τ=0.8 gate: answered by Decider / accuracy of those / system accuracy | 71% / 98.4% / 90.9% | – |
| τ=0.9 gate: answered by Decider / accuracy of those / system accuracy | 64% / 99.1% / 90.6% | – |
| latency per query (CPU, median) | 12.4 s | 2.1 s (API) |

- **Setup:** one 151-way `choice` question per query; the options are the label names, with domain hints in their descriptions.
- **Subset:** 350 stratified test queries (2 per intent plus 50 out-of-scope, so 14% out of scope against 18% in the full test split). CPU latency made the full split impractical.
- **Accuracy: it is as accurate as the DeepSeek teacher, not more.** On 350 queries the uncertainty is large (`python -m jit.extras decider`; results in `runs/extras/decider.md`):
  - Decider 90.9% (318/350), 95% CI 87.4–93.4%; teacher 89.4% (313/350), 95% CI 85.8–92.2%.
  - Paired on the same queries, the Decider is right where the teacher is wrong on 15 queries, and the reverse on 10. The difference is +1.4 points (95% CI −1.4 to +4.2); exact McNemar p = 0.42.
  - So the two are indistinguishable here. A difference of 1–2 points would need a few thousand queries to resolve.
- **Calibration:** its confidence is calibrated out of the box (ECE 0.054).

## Target-selection rule

Pick the target by how many teacher labels N have accumulated and how much CPU time each recompile may take. Then pick τ on held-out teacher-labelled queries whose out-of-scope share matches the traffic you expect. "Avoided" below is test LLM calls saved at the val-chosen τ, with val reweighted to 18% out of scope.

| N (teacher labels so far) | Target | τ (as chosen on val) | LLM calls avoided | Why |
|---|---|---|---|---|
| < 100 | none: always escalate and keep collecting labels | – | ≤ 3% | fewer than half the labels have been seen; nothing safely beats the teacher |
| 100–300 | semantic cache (kNN) | 0.8–0.95 | 8% → 21% | free to compile (< 0.1 s), so it can recompile after every few labels |
| 300–1,000, fast recompiles | MLP head | 0.8–0.9 | 21% → 56% | best avoided-call rate among targets that compile in seconds |
| ≥ 1,000, fast recompiles | logistic regression | 0.6–0.9 | 46% → 73% | as good as the MLP, about 4× faster to compile, best OOS recall (66–70%); at N=3,000 its val-chosen τ runs slightly hot (−0.6 points) |
| ≥ 300, ~15 min per recompile acceptable | LoRA | 0.5–0.85 | 28% → 64% → 76% | most avoided calls and best calibration, at ~30× the compile time of logistic regression |

Rule of thumb:
- Escalate everything until about 100 labels.
- Use kNN until about 300.
- Then use the MLP head (300–1,000) or logistic regression (≥ 1,000) as the default compile target, recompiled every few hundred labels.
- Upgrade to LoRA when recompiles are rare (a stable distribution) and 3–18 more points of avoided calls are worth minutes of CPU per compile.
- Never hard-code τ: choose it on held-out data whose out-of-scope share matches deployment. Raise it when serving an in-scope label to an out-of-scope query is costly; at τ=0.8, N≥1,000, that happens to 3–8% of out-of-scope queries.

## Discussion and open questions

1. **What is compiling for, if a zero-shot model is this good?**
   - A 2B-parameter decision model (Strands Decider), given no training examples, is about as accurate as the LLM teacher on this task (90.9% vs 89.4% on 350 queries) and better calibrated.
   - On a GPU it would answer in tens of milliseconds, about 30× faster than the API teacher. On our CPU it takes about 12 s per query, slower than the API, so on this hardware the compiled student is still the only fast tier.
   - Possible framings, none tested here:
     - a three-tier runtime: compiled student → Decider → LLM;
     - the Decider as the teacher;
     - the Decider as a compile target that needs zero examples.
   - Its latency could be cut with two-stage prompting (10 domains first, then about 15 intents within the domain), since the 151 options make every prompt long.
2. **When to recompile.** The drift results reduce to one rule: compile continuously when compiles are cheap or the student is still improving, and compile on a detector alarm when compiles are expensive and the student has converged. The break-even is about $0.06 per compile for an abrupt drift and about $0.03 for a gradual one (with logistic regression; one LoRA seed agrees).
3. **Choosing τ.** τ must be chosen on held-out data whose out-of-scope share matches deployment; choosing it on CLINC150's val split as is overshoots. A larger, freshly sampled calibration set would make the choice less noisy, and τ is currently not re-chosen after each recompile.
4. **Teacher choice.** The DeepSeek teacher is good enough (90.5%), but its out-of-scope precision is its weak point (83%). Only this one teacher was used.

### Not done (future work)

- More seeds for the LoRA drift check (one seed takes about 2.5 hours of CPU).
- Repeated drifts, with the detector re-arming, and slower ramps under expensive compiles.
- A stronger alarm response than a single compile, for example a second compile after more new labels.
- Re-choosing τ after each recompile.
- The Decider on the full test split, and on a GPU.
- Comparing against a different teacher model.

## Caveats

- **Compile times are noisy.** Jobs shared the CPU.
- **The Decider numbers come from a 350-query subset**, not the full test split.
- **Costs are hypothetical list prices** at an assumed exchange rate, and compile time is charged at an assumed $1/hour of CPU. The expensive-compile prices are assumed, except in the LoRA check, where compile time is measured. The first ~510 teacher calls (smoke tests and the teacher sanity check) have no cost recorded; that is about $0.27.
- **Small-N ladder results vary across seeds**: N=10 and N=30 have only 10 and 27 labels seen. The std columns show it.
- **LoRA is CPU-trained with a fixed step budget**, with no hyperparameter search.
- **Threshold selection uses CLINC150's val split**, which has a different out-of-scope share from test. The reweighted selection assumes the deployment knows its out-of-scope rate (18% here).
- **Fitted ladder models** are written to `runs/models/{target}_s{seed}_n{N}.pkl` (138 models, 79 MB; `pickle.load` gives an object with `.predict(texts)`). They are not in the repository because they are regenerable; a rerun of the ladder reproduced every earlier accuracy exactly.
- **Drift results are 5 seeds.** Differences between recompiling strategies are a few answers per 1,000 calls, so read the paired columns (how many seeds agree) rather than the means. Window-level numbers (250 calls) move by ±2–3 points from noise alone.
- **Drift runs were made on a Mac with re-computed BGE embeddings.** Rerunning the no-drift stream on them gives 2 more teacher calls than the original (2,285 vs 2,283), with identical accuracy. The runtime changes for drift (new options, all off by default) reproduce the no-drift stream exactly on the same embeddings.
- **CUSUM k and h were set once (0.25σ, 20) and not tuned.** A later sensitivity sweep ([CUSUM sensitivity](#cusum-sensitivity-were-k-and-h-lucky)) shows the default is the most sensitive h at k = 0.25 with no false alarm; the conclusions do not depend on it.
- **The follow-up analyses** (CUSUM sweep, price sensitivity) ran on a Windows PC with recomputed embeddings. They reproduce the original detection delays and the no-drift stream exactly; error counts move by 1–2 answers.

## Reproduce

From the repository root, in a Python virtual environment with the project's dependencies installed. The teacher cache (`runs/teacher_cache.sqlite`) is in the repository, so no API calls are needed. `jit/data.py` downloads CLINC150, and the first run embeds every query with bge-small-en-v1.5 (about 42 s on CPU):

```
python -m jit.ladder                                  # 4 embedding targets x 5 seeds x 6 sizes (~40 min)
python -m jit.ladder --targets lora --seeds 0,1,2 --out ladder_lora_v2.jsonl   # LoRA (~3 h on CPU)
python -m jit.stream_demo --target logreg --tau 0.8
python -m jit.decider_baseline                        # downloads the Decider model (9.6 GB); set HF_HOME to choose where
python -m jit.analyze && python -m jit.plots
python -m jit.drift --seeds 0,1,2,3,4                 # drift: per seed, warm-up + 20 runs; then aggregate (~15 min)
python -m jit.drift --suite uniform --seeds 0,1,2,3,4     # fair comparison: strategies differ only in when they recompile
python -m jit.drift --suite expensive --seeds 0,1,2,3,4   # expensive compiles, converged student
python -m jit.drift --suite gradual --seeds 0,1,2,3,4     # the same, with a 2,000-call ramp
python -m jit.drift --suite lora --seeds 0                # the same with a LoRA student (needs peft; hours on CPU)
python -m jit.drift --plot --seeds 0                  # figures/drift_*.png for seed 0 (needs matplotlib)
python -m jit.drift --suite main --only cusum --seeds 0,1,2,3,4 --k 0.5 --h 10 --out runs/drift_cusum_sweep/k0.5_h10   # one cell of the CUSUM sweep (~10 min)
python -m jit.extras sweep                            # CUSUM sweep table -> runs/extras/cusum_sweep.md
python -m jit.extras figure                           # figures/compile_price.png (from saved drift results)
python -m jit.extras decider                          # Decider vs teacher: confidence intervals, paired test
python -m jit.extras prices                           # no-drift stream under other LLM and CPU prices (~2 min)
```
