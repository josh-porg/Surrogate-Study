# R-FEA: the learner ranking under three ways of choosing the test runs

Relative RMSE of t_fem, 10-fold cross-validation on all 623 runs, direct use.

| learner | random | pressure levels | radius levels |
|---|---|---|---|
| catboost | 0.103 | 0.173 | 0.135 |
| ens_press | 0.110 | 0.142 | 0.127 |
| extratrees | 0.113 | 0.217 | 0.125 |
| rf | 0.115 | 0.267 | 0.138 |
| hetgp | 0.116 | 0.142 | 0.137 |
| xgb | 0.117 | 0.206 | 0.139 |
| rbf_tps | 0.119 | 0.134 | 0.126 |
| smt_krg | 0.119 | 0.163 | 0.137 |
| gp | 0.119 | 0.195 | 0.146 |

Rank (1 = best):

| learner | random | pressure levels | radius levels |
|---|---|---|---|
| catboost | 1 | 5 | 4 |
| ens_press | 2 | 2 | 3 |
| extratrees | 3 | 8 | 1 |
| rf | 4 | 9 | 7 |
| hetgp | 5 | 3 | 6 |
| xgb | 6 | 7 | 8 |
| rbf_tps | 7 | 1 | 2 |
| smt_krg | 8 | 4 | 5 |
| gp | 9 | 6 | 9 |
