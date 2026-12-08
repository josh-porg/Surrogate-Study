# Predictability ladder of E9 (21724 cells)

Target: the method-dependent part R (log error minus its cell mean over methods). CV R² on identical GroupKFold folds; predictions centred within cells. Boosting: n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20.

|  | unseen problems | unseen categories |
|---|---|---|
| best single method | 0.082 | 0.074 |
| linear trends | 0.077 | 0.065 |
| spline trends | 0.054 | 0.038 |
| spline trends + method × category | 0.049 | 0.008 |
| LightGBM | 0.063 | 0.053 |
| LightGBM + category | 0.052 | 0.001 |
| GPBoost | 0.021 | 0.019 |
| GPBoost + category | 0.027 | 0.018 |

## Random-effect variances: linear main effects against trees with random effects (all data)

|  | LMM M0 (method main effects) | GPBoost | GPBoost + category |
|---|---|---|---|
| sigma2_problem | 27.92 | 26.49 | 26.36 |
| sigma2_method_x_problem | 5.512 | 6.948 | 6.82 |
| sigma2_residual | 21.12 | 20.92 | 20.33 |

Share of the M0 method-by-problem variance removed by the tree fixed part: GPBoost -26.0%, GPBoost + category -23.7%.

372 s.
