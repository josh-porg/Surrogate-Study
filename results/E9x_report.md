# E9x — optimization on the surrogate (23176 tasks, 130 problems; records: E9x_optim)

Regret normalised by std(f); success = regret < 0.01. Instances with an unconfirmed f* are excluded.

## 1. Surrogates at the full budget (500d)

| surr | success_avg | geo_regret_avg | best optimizer | success_best | median NRMSE |
|---|---|---|---|---|---|
| truth | 0.707 | 1.36e-05 | pso|none | 0.846 | 0 |
| smt_krg | 0.486 | 0.00166 | direct|none | 0.556 | 0.0678 |
| ens_press | 0.482 | 0.00383 | slsqp|fd | 0.528 | 0.204 |
| hetgp | 0.436 | 0.00391 | slsqp|model | 0.504 | 0.154 |
| smt_kpls | 0.433 | 0.00305 | slsqp|model | 0.503 | 0.181 |
| gp | 0.431 | 0.00424 | slsqp|fd | 0.495 | 0.155 |
| mlp_ens[opt=lbfgs] | 0.394 | 0.0115 | slsqp|model | 0.49 | 0.25 |
| rat_ls[reg=tik] | 0.408 | 0.00352 | slsqp|fd | 0.448 | 0.428 |
| as_gp | 0.378 | 0.00724 | slsqp|model | 0.428 | 0.257 |
| pce_lars | 0.397 | 0.00379 | trust_constr|model | 0.428 | 0.364 |
| rsm2 | 0.387 | 0.00517 | slsqp|fd | 0.427 | 0.468 |
| rat_ls | 0.382 | 0.00578 | slsqp|model | 0.41 | 1.07 |
| rbf_tps | 0.374 | 0.00746 | slsqp|model | 0.405 | 0.298 |
| rf | 0.212 | 0.0883 | cobyla|none | 0.369 | 0.361 |
| krr | 0.339 | 0.0196 | slsqp|model | 0.367 | 0.301 |
| mars | 0.219 | 0.0432 | cobyla|none | 0.259 | 0.339 |
| lgbm | 0.139 | 0.19 | cobyla|none | 0.249 | 0.376 |
| catboost | 0.171 | 0.157 | pso|none | 0.247 | 0.343 |
| idw | 0.154 | 0.164 | cobyla|none | 0.214 | 0.823 |

## 2. H6: does surrogate accuracy predict optimization regret? (Spearman ρ of NRMSE vs regret rankings across surrogates, per problem × instance × n × noise × optimizer)

| cls | count | mean | 25% | 50% | 75% |
|---|---|---|---|---|---|
| first-order SA | 12391.00 | 0.49 | 0.26 | 0.54 | 0.76 |
| global | 4912.00 | 0.53 | 0.31 | 0.59 | 0.79 |
| local derivative-free | 2482.00 | 0.52 | 0.29 | 0.56 | 0.77 |
| local gradient | 12407.00 | 0.47 | 0.23 | 0.53 | 0.75 |

Overall median ρ = 0.55; share of settings with ρ > 0.5: 54%.

## 3. Surrogate gradient vs finite differences (< 1: the surrogate's gradient gives lower regret)

| method | model / fd regret (geo) | model better (share) | pairs |
|---|---|---|---|
| adam | 0.91 | 0.27 | 22179 |
| basin_hopping | 0.73 | 0.31 | 22179 |
| bb_gd | 0.95 | 0.24 | 22179 |
| ipopt_multistart | 0.41 | 0.42 | 22179 |
| lbfgsb | 0.67 | 0.30 | 22179 |
| robbins_monro | 0.70 | 0.34 | 22179 |
| sgd_momentum | 0.89 | 0.27 | 22179 |
| slsqp | 0.69 | 0.31 | 22179 |
| trust_constr | 0.66 | 0.39 | 22179 |

By surrogate:

| surr | model / fd (geo) |
|---|---|
| as_gp | 0.83 |
| catboost | 0.96 |
| ens_press | 0.86 |
| gp | 0.81 |
| hetgp | 0.75 |
| idw | 0.92 |
| krr | 0.91 |
| lgbm | 0.98 |
| mars | 0.91 |
| mlp_ens[opt=lbfgs] | 0.19 |
| pce_lars | 0.86 |
| rat_ls | 0.90 |
| rat_ls[reg=tik] | 0.90 |
| rbf_tps | 0.90 |
| rf | 0.97 |
| rsm2 | 0.89 |
| smt_kpls | 0.21 |
| smt_krg | 0.28 |
| truth | 0.56 |

## 4. Optimizing the surrogate vs taking the best training point

Best optimizer on the surrogate beats the best training point in 63% of tasks; geometric-mean regret 0.00133 vs 0.0356.

## 5. Success rate vs evaluations (×d), averaged over optimizers

| surr | 10 | 20 | 50 | 100 | 200 | 500 |
|---|---|---|---|---|---|---|
| ens_press | 0.32 | 0.38 | 0.43 | 0.46 | 0.47 | 0.48 |
| hetgp | 0.29 | 0.34 | 0.39 | 0.41 | 0.43 | 0.44 |
| smt_krg | 0.29 | 0.36 | 0.43 | 0.46 | 0.47 | 0.49 |
| truth | 0.41 | 0.50 | 0.60 | 0.65 | 0.68 | 0.71 |

## 6. Best surrogate + optimizer per problem (86 distinct pairs over 130 problems)

| problem | best pair (geo-mean regret) |
|---|---|
| abs_kink | smt_krg + spsa|none |
| ackley | krr + nelder_mead|none |
| ackley_d3 | krr + cobyla|none |
| ackley_d8 | krr + nelder_mead|none |
| additive_d10 | lgbm + direct|none |
| additive_d2 | smt_kpls + cmaes|none |
| additive_d5 | smt_krg + ipopt_multistart|model |
| axis_step_d10 | ens_press + lbfgsb|fd |
| axis_step_d2 | rf + cobyla|none |
| beale | idw + direct|none |
| boha1 | rsm2 + adam|fd |
| braninmodif | smt_krg + slsqp|model |
| camel3 | smt_kpls + trust_constr|model |
| composite_d2 | ens_press + pso|none |
| currin | mlp_ens[opt=lbfgs] + cobyla|none |
| dejong5 | catboost + direct|none |
| dixonpr | smt_kpls + bb_gd|model |
| dixonpr_d10 | pce_lars + robbins_monro|model |
| dixonpr_d3 | rat_ls + ipopt_multistart|fd |
| dixonpr_d8 | pce_lars + robbins_monro|model |
| drop | ens_press + spsa|none |
| easom | ens_press + ipopt_multistart|fd |
| forrester | smt_kpls + slsqp|fd |
| fourier_sparse_d10 | idw + cobyla|none |
| fourier_sparse_d2 | idw + direct|none |
| fourier_sparse_d5 | krr + direct|none |
| gp_draw_d10 | gp + trust_constr|model |
| gp_draw_d5 | krr + trust_constr|model |
| griewank | rsm2 + cobyla|none |
| griewank_d10 | pce_lars + adam|fd |
| griewank_d3 | rsm2 + differential_evolution|none |
| griewank_d8 | pce_lars + sgd_momentum|fd |
| kink_floor_d10 | as_gp + bb_gd|fd |
| kink_floor_d2 | as_gp + adam|fd |
| langer | smt_krg + direct|none |
| levy | rbf_tps + direct|none |
| levy13 | ens_press + robbins_monro|model |
| levy_d3 | rbf_tps + direct|none |
| levy_d8 | pce_lars + spsa|none |
| lowrank_product_d10 | lgbm + direct|none |
| lowrank_product_d2 | smt_kpls + differential_evolution|none |
| lowrank_product_d5 | ens_press + direct|none |
| matya | pce_lars + adam|model |
| mccorm | smt_kpls + differential_evolution|none |
| michal | smt_krg + direct|none |
| michal_d3 | lgbm + pso|none |
| monotone_d10 | ens_press + adam|fd |
| monotone_d2 | as_gp + adam|fd |
| multiscale_d10 | as_gp + adam|fd |
| multiscale_d2 | as_gp + adam|fd |
| multiscale_d5 | ens_press + adam|fd |
| near_pole | catboost + cobyla|none |
| nn_draw_d10 | rbf_tps + pso|none |
| nn_draw_d2 | smt_krg + slsqp|fd |
| nn_draw_d5 | rbf_tps + direct|none |
| nonstationary_d10 | hetgp + cmaes|none |
| nonstationary_d2 | smt_krg + cmaes|none |
| nonstationary_d5 | hetgp + cmaes|none |
| oblique_step_d2 | idw + trust_constr|model |
| oblique_step_d5 | mars + spsa|none |
| otlcircuit | as_gp + basin_hopping|model |
| park | gp + sgd_momentum|fd |
| perm0db | smt_kpls + sgd_momentum|model |
| perm0db_d10 | mars + direct|none |
| perm0db_d3 | smt_kpls + pso|none |
| perm0db_d5 | idw + lbfgsb|model |
| perm0db_d8 | pce_lars + robbins_monro|fd |
| permdb | smt_kpls + lbfgsb|model |
| permdb_d10 | idw + lbfgsb|fd |
| permdb_d3 | smt_kpls + sgd_momentum|fd |
| permdb_d5 | idw + cobyla|none |
| permdb_d8 | idw + cobyla|none |
| plateau_bump_d10 | krr + direct|none |
| plateau_bump_d2 | krr + slsqp|model |
| pole_knee_d10 | rat_ls + pso|none |
| pole_knee_d2 | rat_ls[reg=tik] + nelder_mead|none |
| powersum | as_gp + adam|fd |
| quadratic_d10 | rsm2 + adam|fd |
| quadratic_d2 | pce_lars + adam|fd |
| rastr_d10 | pce_lars + robbins_monro|fd |
| rastr_d3 | catboost + pso|none |
| rastr_d8 | catboost + cmaes|none |
| ratio2d | gp + nelder_mead|none |
| regime_d10 | rsm2 + ipopt_multistart|model |
| regime_d2 | mlp_ens[opt=lbfgs] + pso|none |
| resonance2d | rsm2 + cobyla|none |
| ridge_pole_d10 | as_gp + adam|fd |
| ridge_pole_d3 | mlp_ens[opt=lbfgs] + pso|none |
| ridge_pole_d5 | mlp_ens[opt=lbfgs] + adam|fd |
| rosen | smt_kpls + slsqp|model |
| rosen_d10 | pce_lars + robbins_monro|fd |
| rosen_d3 | pce_lars + ipopt_multistart|fd |
| rosen_d8 | pce_lars + spsa|none |
| rotated_ridge_d10 | mlp_ens[opt=lbfgs] + adam|fd |
| rotated_ridge_d2 | as_gp + nelder_mead|none |
| rotated_ridge_d2+dummy8 | as_gp + ipopt_multistart|fd |
| rotated_ridge_d5+dummy8 | as_gp + ipopt_multistart|model |
| rothyp | pce_lars + adam|fd |
| rothyp_d3 | pce_lars + adam|fd |
| rothyp_d5 | pce_lars + adam|fd |
| rothyp_d8 | pce_lars + adam|fd |
| runge | ens_press + cmaes|none |
| shubert | rat_ls + kiefer_wolfowitz|none |
| smooth_trig_d2 | as_gp + cobyla|none |
| smooth_trig_d2+dummy8 | as_gp + cmaes|none |
| smooth_trig_d5+dummy8 | as_gp + lbfgsb|fd |
| step1d | catboost + cmaes|none |
| stybtang_d10 | lgbm + direct|none |
| stybtang_d3 | pce_lars + trust_constr|model |
| stybtang_d5 | smt_krg + differential_evolution|none |
| stybtang_d8 | lgbm + differential_evolution|none |
| sumsqu | pce_lars + adam|fd |
| sumsqu_d10 | pce_lars + adam|fd |
| sumsqu_d3 | pce_lars + adam|fd |
| sumsqu_d8 | pce_lars + adam|fd |
| thesis_anisotropic | hetgp + nelder_mead|none |
| thesis_clamp_floor | as_gp + cmaes|none |
| thesis_cliff | mars + cobyla|none |
| thesis_oscillatory | hetgp + cmaes|none |
| thesis_smooth | rsm2 + nelder_mead|none |
| tree_draw_d10 | rsm2 + direct|none |
| tree_draw_d2 | lgbm + direct|none |
| trid | pce_lars + adam|fd |
| trid_d10 | rsm2 + adam|model |
| trid_d3 | pce_lars + adam|fd |
| trid_d8 | rsm2 + adam|model |
| zakharov | smt_kpls + ipopt_multistart|model |
| zakharov_d10 | idw + lbfgsb|fd |
| zakharov_d3 | rat_ls[reg=tik] + cmaes|none |
| zakharov_d8 | as_gp + ipopt_multistart|fd |

## 8. Cost: optimizers at matched evaluation budgets

Success at 10d / 50d / 500d evaluations (scored when the counter reaches the checkpoint, so overshooting the cap gives no advantage); budget used = evaluations ÷ (500·d), median and share of runs past the cap; wall = median seconds per run. Model-gradient calls are free here (not counted).

### on the surrogates

| opt | success_10 | success_50 | success_500 | used_median | past_cap | wall_s | rank_10 | rank_50 | rank_500 |
|---|---|---|---|---|---|---|---|---|---|
| cobyla|none | 0.347 | 0.388 | 0.391 | 0.231 | 0 | 1.53 | 3 | 1 | 1 |
| pso|none | 0.181 | 0.344 | 0.383 | 0.994 | 0 | 0.805 | 18 | 8 | 2 |
| slsqp|model | 0.379 | 0.382 | 0.382 | 0.036 | 9.27e-05 | 0.205 | 1 | 2 | 3 |
| trust_constr|model | 0.346 | 0.368 | 0.375 | 0.171 | 0 | 2.97 | 4 | 4 | 4 |
| cmaes|none | 0.174 | 0.348 | 0.373 | 0.522 | 0.296 | 1.06 | 20 | 7 | 5 |
| lbfgsb|model | 0.364 | 0.371 | 0.371 | 0.041 | 0.000232 | 0.374 | 2 | 3 | 6 |
| ipopt_multistart|model | 0.318 | 0.356 | 0.37 | 0.9 | 0.484 | 1.87 | 7 | 5 | 7 |
| nelder_mead|none | 0.156 | 0.314 | 0.361 | 0.573 | 0 | 0.655 | 22 | 17 | 8 |
| slsqp|fd | 0.314 | 0.356 | 0.359 | 0.132 | 0.0032 | 0.134 | 8 | 6 | 9 |
| direct|none | 0.197 | 0.327 | 0.353 | 1 | 0.589 | 0.567 | 16 | 15 | 10 |
| differential_evolution|none | 0.147 | 0.207 | 0.35 | 0.99 | 0 | 1.43 | 23 | 25 | 11 |
| spsa|none | 0.17 | 0.274 | 0.349 | 1 | 0.962 | 1.23 | 21 | 21 | 12 |
| lbfgsb|fd | 0.303 | 0.334 | 0.346 | 0.222 | 0.128 | 0.221 | 9 | 13 | 13 |
| trust_constr|fd | 0.244 | 0.316 | 0.345 | 0.936 | 0.396 | 1.8 | 11 | 16 | 14 |
| basin_hopping|model | 0.332 | 0.342 | 0.344 | 0.056 | 0.0051 | 0.49 | 5 | 9 | 15 |
| adam|model | 0.198 | 0.333 | 0.34 | 1 | 0 | 8.12 | 15 | 14 | 16 |
| sgd_momentum|model | 0.235 | 0.336 | 0.34 | 1 | 0 | 8.1 | 14 | 11 | 17 |
| adam|fd | 0.129 | 0.171 | 0.339 | 1 | 1 | 0.581 | 24 | 26 | 18 |
| bb_gd|fd | 0.189 | 0.336 | 0.338 | 1 | 1 | 0.268 | 17 | 12 | 19 |
| sgd_momentum|fd | 0.128 | 0.212 | 0.337 | 1 | 1 | 0.511 | 25 | 24 | 20 |
| bb_gd|model | 0.332 | 0.337 | 0.337 | 1 | 0 | 7.88 | 6 | 10 | 21 |
| basin_hopping|fd | 0.284 | 0.306 | 0.326 | 0.312 | 0.163 | 0.341 | 10 | 18 | 22 |
| ipopt_multistart|fd | 0.0584 | 0.289 | 0.321 | 2.42 | 0.909 | 2.7 | 26 | 19 | 23 |
| kiefer_wolfowitz|none | 0.238 | 0.284 | 0.297 | 1 | 0 | 1.07 | 12 | 20 | 24 |
| robbins_monro|model | 0.238 | 0.271 | 0.294 | 1 | 0 | 7.98 | 13 | 22 | 25 |
| robbins_monro|fd | 0.174 | 0.235 | 0.268 | 1 | 1 | 0.547 | 19 | 23 | 26 |

### on the true function

| opt | success_10 | success_50 | success_500 | used_median | past_cap | wall_s | rank_10 | rank_50 | rank_500 |
|---|---|---|---|---|---|---|---|---|---|
| pso|none | 0.28 | 0.622 | 0.846 | 0.994 | 0 | 0.107 | 17 | 14 | 1 |
| cmaes|none | 0.278 | 0.67 | 0.841 | 0.529 | 0.0761 | 0.379 | 18 | 10 | 2 |
| ipopt_multistart|model | 0.609 | 0.757 | 0.825 | 0.27 | 0.15 | 0.345 | 5 | 4 | 3 |
| trust_constr|model | 0.674 | 0.775 | 0.822 | 0.137 | 0 | 1.44 | 3 | 2 | 4 |
| differential_evolution|none | 0.219 | 0.35 | 0.808 | 0.99 | 0 | 0.322 | 23 | 23 | 5 |
| cobyla|none | 0.591 | 0.745 | 0.803 | 0.281 | 0 | 1.41 | 7 | 5 | 6 |
| slsqp|model | 0.715 | 0.783 | 0.8 | 0.054 | 0 | 0.0489 | 1 | 1 | 7 |
| trust_constr|fd | 0.436 | 0.702 | 0.798 | 0.851 | 0.367 | 1.31 | 11 | 8 | 8 |
| slsqp|fd | 0.581 | 0.743 | 0.797 | 0.177 | 0 | 0.06 | 8 | 6 | 9 |
| lbfgsb|fd | 0.565 | 0.739 | 0.784 | 0.284 | 0.0803 | 0.084 | 9 | 7 | 10 |
| lbfgsb|model | 0.712 | 0.773 | 0.78 | 0.0487 | 0 | 0.0624 | 2 | 3 | 11 |
| nelder_mead|none | 0.26 | 0.605 | 0.764 | 0.619 | 0 | 0.139 | 19 | 16 | 12 |
| direct|none | 0.309 | 0.636 | 0.761 | 0.582 | 0.384 | 0.06 | 16 | 12 | 13 |
| basin_hopping|fd | 0.535 | 0.641 | 0.72 | 0.383 | 0.129 | 0.119 | 10 | 11 | 14 |
| basin_hopping|model | 0.627 | 0.694 | 0.713 | 0.065 | 0 | 0.0848 | 4 | 9 | 15 |
| ipopt_multistart|fd | 0.0803 | 0.591 | 0.713 | 1.38 | 0.921 | 0.869 | 26 | 18 | 15 |
| adam|model | 0.38 | 0.624 | 0.657 | 1 | 0 | 0.811 | 13 | 13 | 17 |
| adam|fd | 0.189 | 0.277 | 0.646 | 1 | 1 | 0.134 | 24 | 26 | 18 |
| sgd_momentum|model | 0.395 | 0.603 | 0.631 | 1 | 0 | 0.782 | 12 | 17 | 19 |
| bb_gd|model | 0.597 | 0.619 | 0.62 | 1 | 0 | 0.783 | 6 | 15 | 20 |
| sgd_momentum|fd | 0.186 | 0.321 | 0.619 | 1 | 1 | 0.132 | 25 | 25 | 21 |
| bb_gd|fd | 0.249 | 0.578 | 0.617 | 1 | 1 | 0.119 | 21 | 19 | 22 |
| spsa|none | 0.235 | 0.42 | 0.606 | 1 | 0.964 | 0.214 | 22 | 21 | 23 |
| kiefer_wolfowitz|none | 0.364 | 0.498 | 0.535 | 1 | 0 | 0.168 | 14 | 20 | 24 |
| robbins_monro|model | 0.343 | 0.408 | 0.471 | 1 | 0 | 0.78 | 15 | 22 | 25 |
| robbins_monro|fd | 0.25 | 0.332 | 0.406 | 1 | 1 | 0.127 | 20 | 24 | 26 |

## 7. H7: success rate at matched true-evaluation cost (columns: true evaluations ÷ d)

Fit-once rows use the best fixed optimizer per surrogate (chosen on all problems: optimistic).

| approach | 10 | 20 | 50 |
|---|---|---|---|
| optimizer on f: slsqp|fd | 0.58 | 0.69 | 0.74 |
| managed: tr_model_mgmt | 0.53 | 0.65 | 0.71 |
| managed: dycors | 0.58 | 0.62 | 0.67 |
| fit once: smt_krg + lbfgsb|model | nan | nan | 0.64 |
| managed: turbo | 0.39 | 0.56 | 0.63 |
| managed: ego | 0.44 | 0.55 | 0.62 |
| fit once: smt_kpls + slsqp|model | 0.44 | nan | 0.59 |
| fit once: ens_press + lbfgsb|model | nan | nan | 0.58 |
| fit once: hetgp + slsqp|model | 0.43 | nan | 0.57 |
| fit once: gp + slsqp|model | nan | nan | 0.56 |
| fit once: rat_ls[reg=tik] + ipopt_multistart|model | nan | nan | 0.56 |
| fit once: mlp_ens[opt=lbfgs] + cobyla|none | nan | nan | 0.55 |
| fit once: rat_ls + slsqp|model | nan | nan | 0.53 |
| fit once: pce_lars + lbfgsb|fd | nan | nan | 0.48 |
| fit once: as_gp + slsqp|model | 0.39 | nan | 0.47 |
| fit once: rsm2 + slsqp|fd | 0.40 | nan | 0.46 |
| fit once: rbf_tps + ipopt_multistart|model | nan | nan | 0.46 |
| fit once: rf + cobyla|none | 0.30 | nan | 0.44 |
| managed: ego_bootstrap | 0.29 | 0.36 | 0.42 |
| fit once: krr + pso|none | nan | nan | 0.41 |
| fit once: lgbm + cobyla|none | 0.19 | nan | 0.31 |
| fit once: catboost + pso|none | 0.19 | nan | 0.30 |
| fit once: mars + cobyla|none | 0.22 | nan | 0.30 |
| baseline: sobol | 0.17 | 0.22 | 0.28 |
| baseline: random | 0.16 | 0.22 | 0.28 |

Geometric-mean regret:

| approach | 10 | 20 | 50 |
|---|---|---|---|
| optimizer on f: slsqp|fd | 0.000292 | 2.12e-05 | 3.7e-06 |
| managed: tr_model_mgmt | 0.00147 | 0.000422 | 0.000146 |
| managed: dycors | 0.00133 | 0.000447 | 0.000163 |
| fit once: smt_krg + lbfgsb|model | nan | nan | 8.41e-05 |
| managed: turbo | 0.0185 | 0.00423 | 0.00137 |
| managed: ego | 0.0057 | 0.00156 | 0.000524 |
| fit once: smt_kpls + slsqp|model | 0.00263 | nan | 0.000108 |
| fit once: ens_press + lbfgsb|model | nan | nan | 0.000695 |
| fit once: hetgp + slsqp|model | 0.00458 | nan | 0.00035 |
| fit once: gp + slsqp|model | nan | nan | 0.000429 |
| fit once: rat_ls[reg=tik] + ipopt_multistart|model | nan | nan | 0.000202 |
| fit once: mlp_ens[opt=lbfgs] + cobyla|none | nan | nan | 0.00105 |
| fit once: rat_ls + slsqp|model | nan | nan | 0.000364 |
| fit once: pce_lars + lbfgsb|fd | nan | nan | 0.000559 |
| fit once: as_gp + slsqp|model | 0.00565 | nan | 0.00122 |
| fit once: rsm2 + slsqp|fd | 0.00296 | nan | 0.00147 |
| fit once: rbf_tps + ipopt_multistart|model | nan | nan | 0.00204 |
| fit once: rf + cobyla|none | 0.0198 | nan | 0.00512 |
| managed: ego_bootstrap | 0.0638 | 0.0346 | 0.0189 |
| fit once: krr + pso|none | nan | nan | 0.00735 |
| fit once: lgbm + cobyla|none | 0.0526 | nan | 0.0127 |
| fit once: catboost + pso|none | 0.0847 | nan | 0.0262 |
| fit once: mars + cobyla|none | 0.0372 | nan | 0.0111 |
| baseline: sobol | 0.177 | 0.131 | 0.0886 |
| baseline: random | 0.183 | 0.132 | 0.089 |
