**Total cost from the divergence point (call 4,001) to call 10,000, under *both*, by compile price** (LLM calls at list price + compiles × price; mean over 5 seeds)

| suite | strategy | compiles | $0.001 | $0.01 | $0.05 | $0.1 | $0.25 | $1 |
|---|---|---|---|---|---|---|---|---|
| Abrupt drift | frozen | 0.0 | $1.37 | $1.37 | $1.37 | $1.37 | $1.37 | $1.37 |
| Abrupt drift | every 250 labels | 8.8 | $1.19 | $1.27 | $1.62 | $2.06 | $3.38 | $9.98 |
| Abrupt drift | every 500 calls | 12.0 | $1.19 | $1.30 | $1.78 | $2.38 | $4.18 | $13.18 |
| Abrupt drift | every 1,000 calls | 6.0 | $1.20 | $1.26 | $1.50 | $1.80 | $2.70 | $7.20 |
| Abrupt drift | every 2,000 calls | 3.0 | $1.23 | $1.26 | $1.38 | $1.53 | $1.98 | $4.23 |
| Abrupt drift | only on CUSUM alarm | 1.0 | $1.36 | $1.37 | $1.41 | $1.46 | $1.61 | $2.36 |
| Abrupt drift | break-even, alarm-only vs every 2,000 calls | | $0.063/compile | | | | | |
| Gradual drift | frozen | 0.0 | $1.23 | $1.23 | $1.23 | $1.23 | $1.23 | $1.23 |
| Gradual drift | every 250 labels | 8.2 | $1.10 | $1.18 | $1.51 | $1.92 | $3.15 | $9.30 |
| Gradual drift | every 500 calls | 12.0 | $1.10 | $1.21 | $1.69 | $2.29 | $4.09 | $13.09 |
| Gradual drift | every 1,000 calls | 6.0 | $1.12 | $1.17 | $1.41 | $1.71 | $2.61 | $7.11 |
| Gradual drift | every 2,000 calls | 3.0 | $1.14 | $1.17 | $1.29 | $1.44 | $1.89 | $4.14 |
| Gradual drift | only on CUSUM alarm | 1.0 | $1.21 | $1.22 | $1.26 | $1.31 | $1.46 | $2.21 |
| Gradual drift | break-even, alarm-only vs every 2,000 calls | | $0.034/compile | | | | | |
