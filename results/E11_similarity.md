# R-FEA among the synthetic problems: nearest neighbours in selector-feature space

Features standardised per density by the synthetic sets (median / IQR); size features excluded. Distance averaged over 5 R-FEA training sets and 3 synthetic seeds.

## n = 60 (synthetic density m = 20)

| problem | noise | level | dist | d | category |
|---|---|---|---|---|---|
| rotated_ridge_d2 | none | 0 | 1.67 | 2 | ridge |
| rotated_ridge_d5 | numerical | 0.01 | 1.7 | 5 | ridge |
| rotated_ridge_d2 | additive | 0.01 | 1.7 | 2 | ridge |
| rotated_ridge_d5 | numerical | 0.1 | 1.7 | 5 | ridge |
| rotated_ridge_d5 | additive | 0.1 | 1.7 | 5 | ridge |
| rotated_ridge_d5 | additive | 0.01 | 1.7 | 5 | ridge |
| rotated_ridge_d5 | none | 0 | 1.71 | 5 | ridge |
| thesis_cliff | numerical | 0.1 | 1.75 | 3 | thesis |
| nn_draw_d5 | additive | 0.01 | 1.77 | 5 | prior_draw |
| nn_draw_d5 | none | 0 | 1.77 | 5 | prior_draw |

## n = 140 (synthetic density m = 50)

| problem | noise | level | dist | d | category |
|---|---|---|---|---|---|
| rotated_ridge_d2 | additive | 0.1 | 0.959 | 2 | ridge |
| rotated_ridge_d2 | additive | 0.01 | 1.02 | 2 | ridge |
| rotated_ridge_d2 | none | 0 | 1.03 | 2 | ridge |
| thesis_cliff | additive | 0.1 | 1.26 | 3 | thesis |
| monotone_d2 | additive | 0.1 | 1.27 | 2 | monotone |
| thesis_cliff | numerical | 0.1 | 1.27 | 3 | thesis |
| monotone_d2 | none | 0 | 1.36 | 2 | monotone |
| monotone_d2 | additive | 0.01 | 1.37 | 2 | monotone |
| thesis_cliff | additive | 0.01 | 1.38 | 3 | thesis |
| thesis_cliff | numerical | 0.01 | 1.39 | 3 | thesis |

## n = all (synthetic density m = 100)

| problem | noise | level | dist | d | category |
|---|---|---|---|---|---|
| rotated_ridge_d2 | additive | 0.1 | 0.84 | 2 | ridge |
| rotated_ridge_d2 | additive | 0.01 | 1.09 | 2 | ridge |
| rotated_ridge_d2 | none | 0 | 1.09 | 2 | ridge |
| thesis_cliff | additive | 0.1 | 1.21 | 3 | thesis |
| thesis_cliff | numerical | 0.1 | 1.23 | 3 | thesis |
| thesis_cliff | numerical | 0.01 | 1.43 | 3 | thesis |
| thesis_cliff | additive | 0.01 | 1.44 | 3 | thesis |
| thesis_cliff | none | 0 | 1.46 | 3 | thesis |
| monotone_d2 | additive | 0.1 | 1.51 | 2 | monotone |
| monotone_d2 | additive | 0.01 | 1.57 | 2 | monotone |

Feature profile (R-FEA mean over training sets vs the synthetic distribution):

|  | R-FEA | synthetic 25% | synthetic 50% | synthetic 75% |
|---|---|---|---|---|
| skew | 0.0189 | -0.289 | 0.00221 | 0.61 |
| kurt | -1.2 | -0.679 | -0.266 | 0.855 |
| ties | 0.226 | 0 | 0 | 0 |
| r2_lin | 0.968 | 0.0386 | 0.48 | 0.708 |
| r2_quad | 0.974 | 0.509 | 0.779 | 0.955 |
| r2_knn | 0.955 | 0.567 | 0.81 | 0.917 |
| r2_rf | 0.979 | 0.753 | 0.908 | 0.967 |
| gap_quad_lin | 0.00547 | 0.0276 | 0.174 | 0.376 |
| gap_rf_quad | 0.00564 | -0.0398 | 0.0382 | 0.215 |
| gap_knn_quad | -0.019 | -0.127 | -0.0339 | 0.0898 |
| nn_dy | 0.138 | 0.226 | 0.351 | 0.528 |
| nbc_ratio | 1.5 | 1.12 | 1.2 | 1.38 |
| disp_top10 | 0.738 | 0.639 | 0.832 | 0.921 |
| aniso_top | 0.748 | 0.379 | 0.551 | 0.825 |
| eff_dim90 | 1 | 1 | 2 | 4 |

## Does resemblance predict the learner ranking on R-FEA? (Spearman ρ with the R-FEA ranking, direct use)

| n | learners | ρ, 5 nearest cells | ρ, all cells | ρ, 5 random cells (median) | share of random draws ≥ nearest |
|---|---|---|---|---|---|
| 60 | 40 | 0.528 | 0.56 | 0.545 | 0.574 |
| 140 | 40 | 0.567 | 0.59 | 0.536 | 0.316 |
| all | 40 | 0.308 | 0.347 | 0.354 | 0.692 |
