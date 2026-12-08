# Linear mixed-effects model of E9 (21724 cells, 16 methods, 38 problems)

y = log NRMSE (E3) or log regret at 500d (E9); random intercepts for problem and for method within problem; REML. Method effects are relative to `gp`.

## 1. Variance components

|  | M0 (method main effects) | M1 (+ method × log N, noise, log d) | M0 share |
|---|---|---|---|
| sigma2_problem | 27.92 | 28.02 | 0.5117 |
| sigma2_method_x_problem | 5.512 | 5.543 | 0.101 |
| sigma2_residual | 21.12 | 20.99 | 0.3872 |

- Spread of method effects across problems: σ_MP = 2.348 (log units), against a spread of 1.309 in the method main effects: the method-by-problem component is 3.22× the variance of the main effects.
- Method slopes in log N, noise level and log d explain 0.0% of σ²_MP (raw -0.6%).
- Problem category has no predictive value for the remaining method:problem effects of unseen problems (leave-one-problem-out CV R² = -0.19).
- AIC is not defined under REML; log-likelihoods: M0 -64709.4, M1 -64627.2.

## 2. Method main effects (M0; ratio = geometric-mean error relative to gp)

|  | effect vs gp | SE | ratio |
|---|---|---|---|
| smt_krg | -0.775 | 0.603 | 0.461 |
| ens_press | -0.233 | 0.565 | 0.792 |
| smt_kpls | -0.204 | 0.567 | 0.816 |
| pce_lars | -0.152 | 0.565 | 0.859 |
| hetgp | -0.119 | 0.565 | 0.888 |
| rsm2 | -0.1 | 0.565 | 0.905 |
| mlp_ens[opt=lbfgs] | -0.0159 | 0.565 | 0.984 |
| rbf_tps | 0.454 | 0.565 | 1.57 |
| as_gp | 0.988 | 0.565 | 2.68 |
| krr | 1.39 | 0.565 | 4.02 |
| rf | 1.75 | 0.932 | 5.76 |
| mars | 2.34 | 0.565 | 10.4 |
| lgbm | 2.41 | 0.565 | 11.1 |
| catboost | 2.87 | 0.565 | 17.6 |
| idw | 3.71 | 0.565 | 40.8 |

## 3. Method slopes (M1): change in log error per unit (negative = improves); noise slopes are relative to gp, the common noise effect being carried by the noise setting

|  | slope per log N | per log d | per 1 % noise, vs gp |
|---|---|---|---|
| smt_krg | -1.59 | -0.304 | 1.23 |
| pce_lars | -1.5 | -0.111 | 0.634 |
| hetgp | -1.24 | -0.0243 | 0.032 |
| smt_kpls | -1.22 | 1.06 | 1.4 |
| mlp_ens[opt=lbfgs] | -1.21 | -1.02 | 0.00855 |
| gp | -1.12 | 0.133 | 0 |
| as_gp | -0.929 | -0.0372 | 0.0925 |
| lgbm | -0.891 | -0.187 | -0.332 |
| krr | -0.865 | 0.253 | -0.308 |
| ens_press | -0.83 | -0.309 | 0.131 |
| rf | -0.714 | 10.7 | -0.153 |
| mars | -0.685 | -0.00522 | -0.346 |
| rsm2 | -0.6 | -0.566 | 0.762 |
| catboost | -0.559 | 0.922 | -0.445 |
| rbf_tps | -0.481 | -0.607 | -0.158 |
| idw | -0.194 | 1.34 | -0.273 |
