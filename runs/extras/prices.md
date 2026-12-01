**No-drift stream (6,000 calls, logistic regression, τ=0.8) under other prices.** Rerun here: 2283 teacher calls (38%), accuracy 92.6%, 10 compiles, 80 s of compile time. Base prices: $0.00052 per LLM call, $1.0/h of CPU.

| LLM price | CPU price | break-even N* (calls) | JIT cost | always-LLM cost | JIT / always-LLM |
|---|---|---|---|---|---|
| ×1 | ×1 | 289 | $1.21 | $3.13 | 39% |
| ×0.25 | ×1 | 311 | $0.32 | $0.78 | 41% |
| ×0.5 | ×1 | 292 | $0.62 | $1.56 | 39% |
| ×2 | ×1 | 273 | $2.40 | $6.26 | 38% |
| ×4 | ×1 | 140 | $4.78 | $12.52 | 38% |
| ×1 | ×10 | 376 | $1.41 | $3.13 | 45% |
| ×1 | ×100 | never | $3.40 | $3.13 | 109% |
| ×0.25 | ×10 | 1056 | $0.52 | $0.78 | 66% |
