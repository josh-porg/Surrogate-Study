# Variance decomposition of E3 (log NRMSE)

M = method, P = problem, N = samples per dimension, S = noise setting. Shares of the total sum of squares.

## 1. Classical ANOVA on the balanced block ({'M': 39, 'P': 79, 'N': 5, 'S': 3})

|  | SS share |
|---|---|
| P | 0.2420 |
| M×P | 0.1810 |
| seed (replication) | 0.1368 |
| M | 0.1084 |
| N | 0.0903 |
| M×P×N | 0.0709 |
| M×P×S | 0.0501 |
| M×N | 0.0399 |
| M×P×N×S | 0.0189 |
| P×N | 0.0189 |
| P×S | 0.0160 |
| M×S | 0.0098 |
| S | 0.0091 |
| M×N×S | 0.0032 |
| P×N×S | 0.0028 |
| N×S | 0.0019 |

Method main effect 0.108; method × problem 0.181; all method interactions 0.374 (ratio interactions / main = 3.45). The method × problem interaction exceeds the method main effect: no universal winner.

### Noise-type block ({'M': 39, 'P': 21, 'N': 5, 'S': 11})

|  | SS share |
|---|---|
| seed (replication) | 0.1948 |
| P | 0.1907 |
| M×P | 0.1502 |
| M | 0.1360 |
| N | 0.1061 |
| M×P×N | 0.0812 |
| M×N | 0.0556 |
| M×P×S | 0.0182 |
| M×P×N×S | 0.0172 |
| P×N | 0.0140 |
| P×S | 0.0121 |
| S | 0.0108 |
| M×S | 0.0067 |
| M×N×S | 0.0026 |
| P×N×S | 0.0020 |
| N×S | 0.0017 |

## 2. Is the method-dependent part predictable from problem features? (gradient boosting on method, category, d, N, S; cross-validated so test problems / categories are unseen)

|  | cv_R2 | method_main_share |
|---|---|---|
| leave-problem-out | 0.605 | 0.225 |
| leave-category-out | 0.403 | 0.225 |

cv_R2: share of the method-dependent variance (method main effect + all method interactions) predicted for unseen problems; method_main_share: the part a single best method would capture.

## 3. fANOVA of a boosted performance model over method × category × d × N × S (uniform grid)

|  | variance share |
|---|---|
| cat | 0.2460 |
| method | 0.1676 |
| N | 0.1148 |
| method×cat | 0.1121 |
| method×N | 0.0753 |
| method×d | 0.0408 |
| method×cat×S | 0.0323 |
| method×d×N | 0.0282 |
| method×cat×d | 0.0234 |
| cat×d | 0.0218 |
| d | 0.0206 |
| cat×N | 0.0150 |
| method×cat×N | 0.0144 |
| method×cat×d×N | 0.0141 |
| cat×S | 0.0132 |
