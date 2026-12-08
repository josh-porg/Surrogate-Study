# Linear mixed-effects model of E3 (57356 cells, 41 methods, 82 problems)

y = log NRMSE (E3) or log regret at 500d (E9); random intercepts for problem and for method within problem; REML. Method effects are relative to `gp`.

## 1. Variance components

|  | M0 (method main effects) | M1 (+ method × log N, noise, log d) | M0 share |
|---|---|---|---|
| sigma2_problem | 0.9429 | 0.9442 | 0.3708 |
| sigma2_method_x_problem | 0.5943 | 0.5303 | 0.2337 |
| sigma2_residual | 1.006 | 0.839 | 0.3955 |

- Spread of method effects across problems: σ_MP = 0.771 (log units), against a spread of 0.672 in the method main effects: the method-by-problem component is 1.32× the variance of the main effects.
- Method slopes in log N, noise level and log d explain 10.8% of σ²_MP (raw 10.8%).
- Problem category explains a further 5.1% of the remaining method:problem effects for unseen problems (leave-one-problem-out CV on the M1 BLUPs).
- AIC is not defined under REML; log-likelihoods: M0 -85786.9, M1 -80970.4.

## 2. Method main effects (M0; ratio = geometric-mean error relative to gp)

|  | effect vs gp | SE | ratio |
|---|---|---|---|
| smt_krg | -0.274 | 0.127 | 0.76 |
| smt_kpls | -0.172 | 0.127 | 0.842 |
| hetgp | -0.0288 | 0.127 | 0.972 |
| gp_se | 0.00802 | 0.127 | 1.01 |
| as_gp | 0.198 | 0.127 | 1.22 |
| local_gp | 0.202 | 0.127 | 1.22 |
| treed_gp | 0.406 | 0.126 | 1.5 |
| ens_press | 0.429 | 0.127 | 1.54 |
| mlp_ens[opt=lbfgs] | 0.469 | 0.127 | 1.6 |
| pce_lars | 0.524 | 0.126 | 1.69 |
| mlp_ens[opt=adam] | 0.678 | 0.127 | 1.97 |
| dkl | 0.704 | 0.127 | 2.02 |
| rbf_mq | 0.729 | 0.127 | 2.07 |
| krr | 0.741 | 0.127 | 2.1 |
| rbf_tps | 0.838 | 0.127 | 2.31 |
| mc_dropout | 0.85 | 0.127 | 2.34 |
| mls | 0.861 | 0.126 | 2.37 |
| svr | 0.863 | 0.127 | 2.37 |
| ppr | 0.915 | 0.126 | 2.5 |
| catboost | 0.995 | 0.126 | 2.7 |
| kan[opt=lbfgs] | 1.09 | 0.127 | 2.98 |
| cs_cosine | 1.11 | 0.126 | 3.04 |
| mars | 1.11 | 0.126 | 3.04 |
| ok_variogram | 1.12 | 0.127 | 3.07 |
| extratrees | 1.16 | 0.126 | 3.18 |
| lgbm | 1.17 | 0.126 | 3.21 |
| xgb | 1.18 | 0.126 | 3.26 |
| rsm2 | 1.19 | 0.126 | 3.29 |
| ngboost | 1.22 | 0.126 | 3.38 |
| gbt_committee | 1.32 | 0.126 | 3.73 |
| rf | 1.32 | 0.126 | 3.74 |
| qrf | 1.45 | 0.126 | 4.25 |
| poly_ridge | 1.57 | 0.126 | 4.82 |
| delaunay_linear | 1.59 | 0.136 | 4.92 |
| cart | 1.64 | 0.126 | 5.16 |
| knn | 1.68 | 0.126 | 5.37 |
| lipschitz | 1.69 | 0.126 | 5.39 |
| cs_fourier | 1.82 | 0.127 | 6.15 |
| idw | 2.1 | 0.126 | 8.18 |
| gmdh | 3.26 | 0.126 | 25.9 |

## 3. Method slopes (M1): change in log error per unit (negative = improves); noise slopes are relative to gp, the common noise effect being carried by the noise setting

|  | slope per log N | per log d | per 1 % noise, vs gp |
|---|---|---|---|
| gmdh | -1.62 | 2.44 | -0.0601 |
| smt_krg | -0.982 | 0.0342 | 0.0331 |
| smt_kpls | -0.878 | 0.489 | 0.0357 |
| mlp_ens[opt=lbfgs] | -0.805 | -0.232 | -0.0343 |
| kan[opt=lbfgs] | -0.783 | 0.267 | -0.0662 |
| gp_se | -0.765 | -0.0612 | 0.0249 |
| hetgp | -0.754 | 0.0276 | 0.00226 |
| gp | -0.729 | -0.00796 | 0 |
| mlp_ens[opt=adam] | -0.634 | -0.0756 | -0.0737 |
| as_gp | -0.606 | -0.0419 | -0.0266 |
| local_gp | -0.591 | 0.225 | -0.0101 |
| krr | -0.57 | 0.442 | -0.067 |
| dkl | -0.559 | 0.159 | -0.0744 |
| treed_gp | -0.553 | -0.0387 | -0.00972 |
| pce_lars | -0.546 | 1.02 | -0.00897 |
| rbf_mq | -0.544 | 0.311 | -0.0425 |
| ens_press | -0.538 | 0.079 | -0.047 |
| rbf_tps | -0.527 | 0.32 | -0.0773 |
| mls | -0.493 | 0.86 | -0.0274 |
| svr | -0.481 | 0.306 | -0.0749 |
| catboost | -0.472 | 0.00309 | -0.0979 |
| mc_dropout | -0.462 | -0.197 | -0.0927 |
| ok_variogram | -0.461 | 0.254 | -0.093 |
| lgbm | -0.457 | -0.0788 | -0.1 |
| gbt_committee | -0.424 | -0.04 | -0.105 |
| xgb | -0.418 | -0.0218 | -0.102 |
| ppr | -0.399 | 0.154 | -0.0867 |
| mars | -0.395 | 0.129 | -0.0901 |
| ngboost | -0.392 | 0.00218 | -0.1 |
| delaunay_linear | -0.38 | 0.622 | -0.101 |
| cs_fourier | -0.369 | 0.0926 | -0.101 |
| extratrees | -0.368 | 0.243 | -0.0982 |
| qrf | -0.361 | 0.00912 | -0.107 |
| rf | -0.35 | 0.118 | -0.104 |
| cs_cosine | -0.347 | 0.0802 | -0.0949 |
| cart | -0.299 | 0.137 | -0.102 |
| knn | -0.292 | 0.443 | -0.107 |
| lipschitz | -0.264 | 0.543 | -0.103 |
| rsm2 | -0.179 | 0.292 | -0.0606 |
| idw | -0.0909 | 0.47 | -0.11 |
| poly_ridge | -0.0752 | -0.287 | -0.107 |
