# Variance decomposition of E9 (log regret at 500d (best fixed optimizer per surrogate))

M = method, P = problem, N = samples per dimension, S = noise setting. Shares of the total sum of squares.

## 1. Classical ANOVA on the balanced block ({'M': 13, 'P': 38, 'N': 2, 'S': 2})

|  | SS share |
|---|---|
| P | 0.4867 |
| seed (replication) | 0.3384 |
| M×P | 0.1012 |
| M | 0.0317 |
| M×P×N | 0.0165 |
| N | 0.0086 |
| P×N | 0.0050 |
| M×P×S | 0.0045 |
| P×S | 0.0023 |
| M×P×N×S | 0.0019 |
| M×N | 0.0014 |
| S | 0.0006 |
| M×S | 0.0006 |
| P×N×S | 0.0004 |
| M×N×S | 0.0002 |
| N×S | 0.0001 |

Method main effect 0.032; method × problem 0.101; all method interactions 0.126 (ratio interactions / main = 3.99). The method × problem interaction exceeds the method main effect: no universal winner.

## 2. Is the method-dependent part predictable from problem features? (gradient boosting on method, category, d, N, S; cross-validated so test problems / categories are unseen)

|  | cv_R2 | method_main_share |
|---|---|---|
| leave-problem-out | 0.128 | 0.200 |
| leave-category-out | 0.039 | 0.200 |

cv_R2: share of the method-dependent variance (method main effect + all method interactions) predicted for unseen problems; method_main_share: the part a single best method would capture.

## 3. fANOVA of a boosted performance model over method × category × d × N × S (uniform grid)

|  | variance share |
|---|---|
| cat | 0.7610 |
| method×cat | 0.0894 |
| method | 0.0594 |
| cat×d | 0.0292 |
| d | 0.0168 |
| N | 0.0115 |
| method×cat×d | 0.0093 |
| method×d | 0.0074 |
| cat×N | 0.0032 |
| method×cat×N | 0.0018 |
| method×N | 0.0014 |
| cat×S | 0.0013 |
| method×d×N | 0.0012 |
| method×cat×S | 0.0012 |
| cat×d×N | 0.0011 |
