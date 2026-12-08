# Predictability ladder of E3 (57356 cells)

Target: the method-dependent part R (log error minus its cell mean over methods). CV R² on identical GroupKFold folds; predictions centred within cells. Boosting: n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20.

|  | unseen problems | unseen categories |
|---|---|---|
| best single method | 0.221 | 0.217 |
| linear trends | 0.339 | 0.335 |
| spline trends | 0.381 | 0.374 |
| spline trends + method × category | 0.472 | 0.342 |
| LightGBM | 0.477 | 0.450 |
| LightGBM + category | 0.618 | 0.429 |
| GPBoost | 0.468 | 0.447 |
| GPBoost + category | 0.552 | 0.419 |

## Random-effect variances: linear main effects against trees with random effects (all data)

|  | LMM M0 (method main effects) | GPBoost | GPBoost + category |
|---|---|---|---|
| sigma2_problem | 0.9429 | 0.9553 | 0.8578 |
| sigma2_method_x_problem | 0.5943 | 0.5001 | 0.3806 |
| sigma2_residual | 1.006 | 0.5428 | 0.148 |

Share of the M0 method-by-problem variance removed by the tree fixed part: GPBoost 15.8%, GPBoost + category 36.0%.

1163 s.
