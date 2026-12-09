# E15 — the surrogate–optimizer interface (8684 tasks, 38 problems)

Success = normalised regret < 0.01; geometric means floored at 1e-08.

## 1. Success rate per strategy and surrogate family

| strategy | GP | ensembles of surrogates | networks | other | trees | all |
|---|---|---|---|---|---|---|
| gp_bnb | 0.44 | nan | nan | nan | nan | 0.44 |
| pessimistic | 0.44 | 0.40 | 0.45 | 0.28 | 0.14 | 0.36 |
| mean_cmaes | 0.45 | 0.49 | 0.46 | 0.28 | 0.18 | 0.34 |
| member_sgd | nan | 0.46 | 0.45 | 0.30 | 0.06 | 0.33 |
| mean_lbfgsb | 0.45 | 0.49 | 0.44 | 0.28 | 0.11 | 0.30 |
| langevin | 0.43 | 0.48 | 0.44 | 0.28 | 0.12 | 0.30 |
| smoothed_adam | 0.38 | 0.41 | 0.40 | 0.27 | 0.19 | 0.30 |
| thompson_members | nan | 0.48 | 0.32 | 0.23 | 0.10 | 0.30 |
| guard_distance | 0.36 | 0.39 | 0.36 | 0.22 | 0.10 | 0.25 |
| milp_relu | nan | nan | nan | 0.21 | nan | 0.21 |
| cbo | 0.22 | 0.23 | 0.24 | 0.17 | 0.16 | 0.20 |
| milp_trees | nan | nan | nan | nan | 0.13 | 0.13 |

## 2. Paired against mean + L-BFGS-B on the same fit (ratio < 1: the strategy finds lower true regret)

|  | ratio | improved | n |
|---|---|---|---|
| ('cbo', 'GP') | 22.39 | 0.35 | 1472 |
| ('cbo', 'ensembles of surrogates') | 26.43 | 0.32 | 1472 |
| ('cbo', 'networks') | 16.21 | 0.39 | 1472 |
| ('cbo', 'other') | 7.54 | 0.47 | 736 |
| ('cbo', 'trees') | 0.73 | 0.72 | 3532 |
| ('gp_bnb', 'GP') | 1.07 | 0.41 | 736 |
| ('guard_distance', 'GP') | 3.12 | 0.38 | 1472 |
| ('guard_distance', 'ensembles of surrogates') | 3.61 | 0.34 | 1472 |
| ('guard_distance', 'networks') | 3.07 | 0.39 | 1471 |
| ('guard_distance', 'other') | 2.34 | 0.44 | 736 |
| ('guard_distance', 'trees') | 1.26 | 0.06 | 3532 |
| ('langevin', 'GP') | 1.33 | 0.36 | 1472 |
| ('langevin', 'ensembles of surrogates') | 1.37 | 0.33 | 1472 |
| ('langevin', 'networks') | 1.16 | 0.35 | 1472 |
| ('langevin', 'other') | 1.05 | 0.34 | 736 |
| ('langevin', 'trees') | 1.13 | 0.50 | 3532 |
| ('mean_cmaes', 'GP') | 1.00 | 0.41 | 1472 |
| ('mean_cmaes', 'ensembles of surrogates') | 1.26 | 0.42 | 1472 |
| ('mean_cmaes', 'networks') | 1.10 | 0.43 | 1471 |
| ('mean_cmaes', 'other') | 1.37 | 0.40 | 736 |
| ('mean_cmaes', 'trees') | 0.55 | 0.71 | 3532 |
| ('member_sgd', 'ensembles of surrogates') | 1.59 | 0.33 | 1472 |
| ('member_sgd', 'networks') | 0.98 | 0.40 | 1472 |
| ('member_sgd', 'other') | 1.05 | 0.37 | 736 |
| ('member_sgd', 'trees') | 6.62 | 0.10 | 1324 |
| ('milp_relu', 'other') | 2.08 | 0.31 | 548 |
| ('milp_trees', 'trees') | 0.56 | 0.71 | 1863 |
| ('pessimistic', 'GP') | 1.56 | 0.38 | 1472 |
| ('pessimistic', 'ensembles of surrogates') | 2.19 | 0.28 | 1472 |
| ('pessimistic', 'networks') | 0.94 | 0.41 | 1472 |
| ('pessimistic', 'other') | 1.12 | 0.37 | 736 |
| ('pessimistic', 'trees') | 1.15 | 0.16 | 1324 |
| ('smoothed_adam', 'GP') | 2.59 | 0.32 | 1472 |
| ('smoothed_adam', 'ensembles of surrogates') | 3.00 | 0.31 | 1472 |
| ('smoothed_adam', 'networks') | 1.98 | 0.34 | 1472 |
| ('smoothed_adam', 'other') | 1.24 | 0.40 | 736 |
| ('smoothed_adam', 'trees') | 0.40 | 0.71 | 3532 |
| ('thompson_members', 'ensembles of surrogates') | 0.56 | 0.37 | 1472 |
| ('thompson_members', 'networks') | 2.93 | 0.25 | 1472 |
| ('thompson_members', 'other') | 1.59 | 0.26 | 736 |
| ('thompson_members', 'trees') | 2.27 | 0.11 | 1324 |

## 3. Optimizer's curse (surrogate − true value at the pick, ÷ std f; < 0 = promised more than delivered) and distance from the pick to the data

| strategy | curse_median | share_overpromised | dist_to_data |
|---|---|---|---|
| cbo | -0.009 | 0.582 | 0.113 |
| gp_bnb | -0.076 | 0.738 | 0.135 |
| guard_distance | -0.002 | 0.547 | 0.073 |
| langevin | -0.017 | 0.602 | 0.125 |
| mean_cmaes | -0.019 | 0.597 | 0.133 |
| mean_lbfgsb | -0.004 | 0.557 | 0.079 |
| member_sgd | -0.019 | 0.617 | 0.110 |
| milp_relu | -0.156 | 0.592 | 0.146 |
| milp_trees | -0.006 | 0.527 | 0.109 |
| pessimistic | -0.005 | 0.579 | 0.110 |
| smoothed_adam | -0.013 | 0.587 | 0.128 |
| thompson_members | -0.000 | 0.511 | 0.054 |

## 4. Exact optimization of the trained model (MILP for trees and ReLU nets, certified branch-and-bound for GPs): share certified within the time limit, and true-regret ratio against other strategies on the same fit (< 1: the exact optimum is the better design)

|  | tasks | certified | no_point | vs_mean_lbfgsb | better_than_mean_lbfgsb | vs_mean_cmaes | better_than_mean_cmaes | vs_smoothed_adam | better_than_smoothed_adam | vs_cbo | better_than_cbo |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gp_bnb | 736.00 | 0.77 | 0.00 | 1.07 | 0.41 | 1.07 | 0.42 | 0.41 | 0.52 | 0.05 | 0.61 |
| milp_relu | 736.00 | 0.55 | 0.26 | 2.08 | 0.31 | 1.51 | 0.39 | 1.70 | 0.32 | 0.25 | 0.45 |
| milp_trees | 1863.00 | 0.88 | 0.00 | 0.56 | 0.71 | 1.27 | 0.40 | 1.67 | 0.40 | 0.92 | 0.53 |

Certified vs uncertified solves (geometric-mean regret ratio against mean + L-BFGS-B):

|  | ratio | n |
|---|---|---|
| ('gp_bnb', False) | 1.04 | 167 |
| ('gp_bnb', True) | 1.08 | 569 |
| ('milp_relu', False) | 15.37 | 142 |
| ('milp_relu', True) | 1.04 | 406 |
| ('milp_trees', False) | 1.03 | 232 |
| ('milp_trees', True) | 0.51 | 1631 |
