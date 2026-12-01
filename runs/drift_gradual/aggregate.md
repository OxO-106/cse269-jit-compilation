Seeds: [0, 1, 2, 3, 4] (n=5). Cells: mean ± sd over seeds.

| seed | held-out domains | warm-up LLM share (last 1,000) |
|---|---|---|
| 0 | auto_and_commute, small_talk, work | 24% |
| 1 | banking, credit_cards, kitchen_and_dining | 30% |
| 2 | auto_and_commute, banking, utility | 26% |
| 3 | credit_cards, home, utility | 26% |
| 4 | banking, home, kitchen_and_dining | 26% |

**Condition: both**

| strategy | accuracy | excess_errors | excess_first_1000 | llm_share | new_to_llm | new_served_wrong | compiles | cost | detection delay | alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| frozen | 92.1 ± 0.7 | -8 ± 11 | -10 ± 3 | 46% ± 1% | 97% ± 2% | 3.0% ± 1.7% | 0.0 ± 0.0 | $0.97 ± 0.01 | – | – |
| labels | 92.5 ± 0.6 | -23 ± 4 | -9 ± 2 | 41% ± 0% | 70% ± 1% | 1.6% ± 0.9% | 6.4 ± 0.5 | $0.86 ± 0.01 | – | – |
| fixed500 | 92.5 ± 0.5 | -25 ± 5 | -10 ± 1 | 40% ± 0% | 69% ± 1% | 1.6% ± 0.7% | 8.0 ± 0.0 | $0.86 ± 0.00 | – | – |
| fixed1000 | 92.5 ± 0.6 | -24 ± 5 | -10 ± 2 | 41% ± 1% | 73% ± 1% | 1.7% ± 0.9% | 4.0 ± 0.0 | $0.87 ± 0.01 | – | – |
| fixed2000 | 92.4 ± 0.6 | -20 ± 6 | -9 ± 1 | 42% ± 1% | 80% ± 3% | 1.9% ± 1.2% | 2.0 ± 0.0 | $0.88 ± 0.01 | – | – |
| fixed500_alarm | 92.5 ± 0.6 | -23 ± 3 | -10 ± 1 | 40% ± 0% | 69% ± 1% | 1.7% ± 0.8% | 8.0 ± 0.0 | $0.86 ± 0.01 | 768 (400–1021) | – |
| fixed1000_alarm | 92.5 ± 0.6 | -24 ± 7 | -10 ± 2 | 41% ± 0% | 72% ± 1% | 1.9% ± 1.2% | 4.0 ± 0.0 | $0.87 ± 0.01 | 855 (398–1120) | – |
| fixed2000_alarm | 92.4 ± 0.7 | -22 ± 8 | -9 ± 1 | 43% ± 1% | 82% ± 2% | 1.8% ± 1.4% | 2.0 ± 0.0 | $0.89 ± 0.01 | 898 (400–1261) | – |
| alarm_only | 92.4 ± 0.8 | -20 ± 13 | -10 ± 3 | 45% ± 1% | 92% ± 4% | 2.0% ± 1.8% | 1.0 ± 0.0 | $0.95 ± 0.02 | 624 (283–994) | – |

**Condition: new**

| strategy | accuracy | excess_errors | excess_first_1000 | llm_share | new_to_llm | new_served_wrong | compiles | cost | detection delay | alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| frozen | 92.2 ± 0.8 | -14 ± 13 | -11 ± 2 | 41% ± 1% | 97% ± 2% | 3.0% ± 1.6% | 0.0 ± 0.0 | $0.86 ± 0.02 | – | – |
| labels | 92.6 ± 0.7 | -32 ± 9 | -10 ± 3 | 32% ± 1% | 64% ± 2% | 2.1% ± 1.3% | 5.2 ± 0.4 | $0.68 ± 0.02 | – | – |
| fixed500 | 92.6 ± 0.7 | -32 ± 10 | -10 ± 2 | 31% ± 1% | 62% ± 2% | 2.2% ± 1.5% | 8.0 ± 0.0 | $0.67 ± 0.02 | – | – |
| fixed1000 | 92.6 ± 0.7 | -32 ± 10 | -10 ± 2 | 33% ± 1% | 67% ± 1% | 2.1% ± 0.9% | 4.0 ± 0.0 | $0.69 ± 0.02 | – | – |
| fixed2000 | 92.5 ± 0.7 | -28 ± 9 | -9 ± 1 | 35% ± 1% | 75% ± 2% | 2.3% ± 1.4% | 2.0 ± 0.0 | $0.73 ± 0.02 | – | – |
| fixed500_alarm | 92.7 ± 0.6 | -35 ± 3 | -10 ± 2 | 32% ± 1% | 63% ± 2% | 1.8% ± 0.9% | 8.0 ± 0.0 | $0.67 ± 0.02 | 719 (395–1097) | – |
| fixed1000_alarm | 92.6 ± 0.6 | -33 ± 9 | -10 ± 2 | 33% ± 1% | 67% ± 2% | 1.8% ± 0.8% | 4.0 ± 0.0 | $0.69 ± 0.02 | 819 (395–1099) | – |
| fixed2000_alarm | 92.6 ± 0.7 | -29 ± 10 | -9 ± 1 | 35% ± 1% | 76% ± 2% | 1.9% ± 1.2% | 2.0 ± 0.0 | $0.73 ± 0.02 | 1042 (395–1474) | – |
| alarm_only | 92.5 ± 0.8 | -27 ± 13 | -11 ± 2 | 38% ± 2% | 85% ± 6% | 2.1% ± 1.4% | 1.0 ± 0.0 | $0.79 ± 0.03 | 871 (394–1184) | – |

**Condition: oos**

| strategy | accuracy | excess_errors | excess_first_1000 | llm_share | new_to_llm | new_served_wrong | compiles | cost | detection delay | alarms |
|---|---|---|---|---|---|---|---|---|---|---|

**Condition: none**

| strategy | accuracy | excess_errors | excess_first_1000 | llm_share | new_to_llm | new_served_wrong | compiles | cost | detection delay | alarms |
|---|---|---|---|---|---|---|---|---|---|---|

**Total cost from the divergence point to the end, by compile price** (LLM calls at list price + compiles × price; mean over seeds)

| condition/strategy | compiles | $0.001/compile | $0.05/compile | $0.25/compile | $1.0/compile |
|---|---|---|---|---|---|
| both/frozen | 0.0 | $1.23 | $1.23 | $1.23 | $1.23 |
| new/frozen | 0.0 | $1.12 | $1.12 | $1.12 | $1.12 |
| both/labels | 8.2 | $1.10 | $1.51 | $3.15 | $9.30 |
| new/labels | 7.0 | $0.93 | $1.27 | $2.67 | $7.92 |
| both/fixed500 | 12.0 | $1.10 | $1.69 | $4.09 | $13.09 |
| new/fixed500 | 12.0 | $0.92 | $1.51 | $3.91 | $12.91 |
| both/fixed1000 | 6.0 | $1.12 | $1.41 | $2.61 | $7.11 |
| new/fixed1000 | 6.0 | $0.94 | $1.24 | $2.44 | $6.94 |
| both/fixed2000 | 3.0 | $1.14 | $1.29 | $1.89 | $4.14 |
| new/fixed2000 | 3.0 | $0.98 | $1.13 | $1.73 | $3.98 |
| both/fixed500_alarm | 12.0 | $1.10 | $1.69 | $4.09 | $13.09 |
| new/fixed500_alarm | 12.0 | $0.92 | $1.51 | $3.91 | $12.91 |
| both/fixed1000_alarm | 6.0 | $1.12 | $1.41 | $2.61 | $7.11 |
| new/fixed1000_alarm | 6.0 | $0.95 | $1.24 | $2.44 | $6.94 |
| both/fixed2000_alarm | 3.0 | $1.15 | $1.30 | $1.90 | $4.15 |
| new/fixed2000_alarm | 3.0 | $0.99 | $1.13 | $1.73 | $3.98 |
| both/alarm_only | 1.0 | $1.21 | $1.26 | $1.46 | $2.21 |
| new/alarm_only | 1.0 | $1.05 | $1.10 | $1.30 | $2.05 |

**Before the drift and in total (from the divergence point)**

| condition/strategy | compiles before drift | cost before drift | false alarms | errors vs always-LLM before drift | total cost |
|---|---|---|---|---|---|
| both/frozen | 0.0 | $0.260 | 0 | -17.6 | $1.23 |
| new/frozen | 0.0 | $0.260 | 0 | -17.6 | $1.12 |
| both/labels | 1.8 | $0.253 | 0 | -17.4 | $1.11 |
| new/labels | 1.8 | $0.253 | 0 | -17.4 | $0.93 |
| both/fixed500 | 4.0 | $0.255 | 0 | -17.4 | $1.11 |
| new/fixed500 | 4.0 | $0.255 | 0 | -17.4 | $0.93 |
| both/fixed1000 | 2.0 | $0.255 | 0 | -16.4 | $1.12 |
| new/fixed1000 | 2.0 | $0.255 | 0 | -16.4 | $0.95 |
| both/fixed2000 | 1.0 | $0.262 | 0 | -17.6 | $1.15 |
| new/fixed2000 | 1.0 | $0.262 | 0 | -17.6 | $0.99 |
| both/fixed500_alarm | 4.0 | $0.255 | 0 | -17.4 | $1.11 |
| new/fixed500_alarm | 4.0 | $0.255 | 0 | -17.4 | $0.93 |
| both/fixed1000_alarm | 2.0 | $0.255 | 0 | -16.4 | $1.12 |
| new/fixed1000_alarm | 2.0 | $0.255 | 0 | -16.4 | $0.95 |
| both/fixed2000_alarm | 1.0 | $0.262 | 0 | -17.6 | $1.15 |
| new/fixed2000_alarm | 1.0 | $0.262 | 0 | -17.6 | $0.99 |
| both/alarm_only | 0.0 | $0.260 | 0 | -17.6 | $1.21 |
| new/alarm_only | 0.0 | $0.260 | 0 | -17.6 | $1.05 |

**Paired differences (a − b, same seed and stream)**: mean ± sd, and in how many seeds a is better

| a − b | condition | errors vs always-LLM | first 1,000 calls | new domains answered wrong | cost |
|---|---|---|---|---|---|
| fixed500_alarm − fixed500 | both | +2 ± 3 (1/5) | +0 ± 0 (0/5) | 0.1% ± 0.2% (0/5) | $-0.00 ± 0.01 (4/5) |
| fixed500_alarm − fixed500 | new | -3 ± 7 (3/5) | +0 ± 0 (0/5) | -0.4% ± 0.8% (2/5) | $0.00 ± 0.01 (2/5) |
| fixed1000_alarm − fixed1000 | both | +1 ± 6 (3/5) | +0 ± 0 (0/5) | 0.3% ± 0.4% (1/5) | $0.00 ± 0.00 (2/5) |
| fixed1000_alarm − fixed1000 | new | -0 ± 4 (1/5) | +0 ± 0 (0/5) | -0.3% ± 0.4% (4/5) | $0.00 ± 0.00 (1/5) |
| fixed2000_alarm − fixed2000 | both | -2 ± 5 (3/5) | +0 ± 0 (0/5) | -0.1% ± 0.6% (2/5) | $0.01 ± 0.01 (1/5) |
| fixed2000_alarm − fixed2000 | new | -2 ± 5 (3/5) | +0 ± 0 (0/5) | -0.3% ± 0.6% (3/5) | $0.00 ± 0.01 (1/5) |
| alarm_only − frozen | both | -12 ± 4 (5/5) | +0 ± 0 (0/5) | -1.0% ± 0.1% (5/5) | $-0.02 ± 0.01 (5/5) |
| alarm_only − frozen | new | -13 ± 1 (5/5) | +0 ± 0 (0/5) | -0.9% ± 0.4% (5/5) | $-0.07 ± 0.03 (5/5) |
| alarm_only − fixed2000 | both | +0 ± 8 (4/5) | -1 ± 3 (3/5) | 0.1% ± 1.0% (2/5) | $0.06 ± 0.03 (0/5) |
| alarm_only − fixed2000 | new | +0 ± 4 (2/5) | -2 ± 3 (3/5) | -0.1% ± 0.7% (1/5) | $0.06 ± 0.04 (0/5) |
