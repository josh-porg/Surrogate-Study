# E11 — real FEA transfer (10788 fits)

Relative RMSE of t_fem on the held-out 20 %. The free scalar model alone: 0.362.

## n_train = 140

| cfg | aug | direct | tmf | best use | best |
|---|---|---|---|---|---|
| catboost | 0.136 | 0.145 | 0.126 | tmf | 0.126 |
| ens_press | 0.128 | 0.127 | 0.128 | direct | 0.127 |
| hetgp | 0.131 | 0.133 | 0.151 | aug | 0.131 |
| local_gp | 0.132 | 0.134 | 0.161 | aug | 0.132 |
| rbf_tps | 0.135 | 0.132 | 0.136 | direct | 0.132 |
| gp | 0.133 | 0.134 | 0.162 | aug | 0.133 |
| rf | 0.157 | 0.179 | 0.134 | tmf | 0.134 |
| smt_krg | 0.135 | 0.136 | 0.135 | tmf | 0.135 |
| as_gp | 0.136 | 0.135 | 0.175 | direct | 0.135 |
| ngboost | 0.148 | 0.155 | 0.136 | tmf | 0.136 |
| gbt_committee | 0.149 | 0.173 | 0.137 | tmf | 0.137 |
| extratrees | 0.137 | 0.157 | 0.137 | aug | 0.137 |
| smt_kpls | 0.142 | 0.139 | 0.138 | tmf | 0.138 |
| xgb | 0.147 | 0.154 | 0.139 | tmf | 0.139 |
| ppr | 0.139 | 0.140 | 0.156 | aug | 0.139 |

## n_train = all

| cfg | aug | direct | tmf | best use | best |
|---|---|---|---|---|---|
| catboost | 0.103 | 0.106 | 0.108 | aug | 0.103 |
| xgb | 0.107 | 0.113 | 0.111 | aug | 0.107 |
| extratrees | 0.108 | 0.114 | 0.120 | aug | 0.108 |
| gbt_committee | 0.109 | 0.112 | 0.114 | aug | 0.109 |
| ngboost | 0.109 | 0.113 | 0.110 | aug | 0.109 |
| lgbm | 0.111 | 0.120 | 0.111 | aug | 0.111 |
| ens_press | 0.112 | 0.113 | 0.114 | aug | 0.112 |
| rf | 0.121 | 0.123 | 0.112 | tmf | 0.112 |
| qrf | 0.127 | 0.136 | 0.114 | tmf | 0.114 |
| hetgp | 0.116 | 0.117 | 0.120 | aug | 0.116 |
| local_gp | 0.118 | 0.125 | 0.135 | aug | 0.118 |
| gp | 0.119 | 0.134 | 0.130 | aug | 0.119 |
| as_gp | 0.120 | 0.130 | 0.134 | aug | 0.120 |
| rbf_tps | 0.121 | 0.122 | 0.125 | aug | 0.121 |
| smt_krg | 0.123 | 0.121 | 0.123 | direct | 0.121 |

## n_train = 60

| cfg | aug | direct | tmf | best use | best |
|---|---|---|---|---|---|
| ens_press | 0.144 | 0.146 | 0.146 | aug | 0.144 |
| rbf_tps | 0.147 | 0.145 | 0.152 | direct | 0.145 |
| mlp_ens[opt=adam] | 0.148 | 0.151 | 0.174 | aug | 0.148 |
| local_gp | 0.150 | 0.154 | 0.192 | aug | 0.150 |
| gp | 0.150 | 0.155 | 0.196 | aug | 0.150 |
| smt_krg | 0.150 | 0.150 | 0.158 | aug | 0.150 |
| poly_ridge | 0.165 | 0.151 | 0.187 | direct | 0.151 |
| hetgp | 0.152 | 0.156 | 0.183 | aug | 0.152 |
| as_gp | 0.154 | 0.152 | 0.202 | direct | 0.152 |
| catboost | 0.172 | 0.212 | 0.152 | tmf | 0.152 |
| krr | 0.154 | 0.205 | 0.163 | aug | 0.154 |
| ok_variogram | 0.165 | 0.175 | 0.154 | tmf | 0.154 |
| smt_kpls | 0.154 | 0.156 | 0.161 | aug | 0.154 |
| ppr | 0.157 | 0.155 | 0.194 | direct | 0.155 |
| rsm2 | 0.236 | 0.155 | 0.158 | direct | 0.155 |

## Use of the scalar model, paired (< 1: the first is more accurate)

| comparison | geo ratio (all fits) | learners where row better | Wilcoxon p (per learner means) |
|---|---|---|---|
| tmf / direct | 1.07 | 0.525 | 0.248 |
| aug / direct | 0.93 | 0.7 | 0.0125 |
| aug / tmf | 0.86 | 0.5 | 0.765 |

## Transfer: E3 overall ranking vs R-FEA ranking (n = all, best use per learner not taken)

Spearman ρ = 0.33 over 40 learners.

## Retrospective active learning on the FEA cache (relative RMSE vs the random scout, geometric mean over deliverables and splits; < 1 = better than random)

| scout | 30 | 60 | 140 |
|---|---|---|---|
| gbt_committee:max_variance | 1.23 | 1.13 | 0.97 |
| gp:eigf | 0.86 | 0.86 | 0.90 |
| gp:imse_alc | 0.79 | 0.81 | 0.91 |
| gp:max_variance | 0.86 | 0.88 | 0.95 |
| gp:mepe | 1.01 | 0.92 | 0.91 |
| gp:sfcvt | 1.13 | 1.00 | 0.97 |
| gp:tead | 0.83 | 0.90 | 0.90 |
| mlp_ens:masa | 0.86 | 0.89 | 0.91 |
| none:lola_voronoi | 0.86 | 0.89 | 0.90 |
| none:mipt | 1.07 | 0.95 | 0.90 |
| none:random | 1.00 | 1.00 | 1.00 |
| none:seq_maximin | 0.83 | 0.83 | 0.95 |
| qrf:max_variance | 1.27 | 1.26 | 1.02 |

Optimizer proxy at all design sizes: mean true percentile of the run the surrogate would pick (0 = best):

| scout | catboost | extratrees | gp | mlp_ens[lbfgs] | pce_lars | rbf_tps | rf | smt_krg |
|---|---|---|---|---|---|---|---|---|
| gbt_committee:max_variance | 0.033 | 0.046 | 0.054 | 0.077 | 0.050 | 0.062 | 0.061 | 0.056 |
| gp:eigf | 0.032 | 0.043 | 0.040 | 0.037 | 0.044 | 0.049 | 0.058 | 0.048 |
| gp:imse_alc | 0.016 | 0.031 | 0.031 | 0.030 | 0.049 | 0.045 | 0.037 | 0.034 |
| gp:max_variance | 0.022 | 0.033 | 0.029 | 0.027 | 0.048 | 0.051 | 0.044 | 0.030 |
| gp:mepe | 0.033 | 0.040 | 0.034 | 0.037 | 0.047 | 0.050 | 0.051 | 0.031 |
| gp:sfcvt | 0.049 | 0.046 | 0.038 | 0.040 | 0.072 | 0.052 | 0.064 | 0.038 |
| gp:tead | 0.041 | 0.031 | 0.041 | 0.034 | 0.043 | 0.049 | 0.063 | 0.029 |
| mlp_ens:masa | 0.024 | 0.030 | 0.029 | 0.026 | 0.039 | 0.052 | 0.040 | 0.028 |
| none:lola_voronoi | 0.035 | 0.038 | 0.033 | 0.026 | 0.041 | 0.049 | 0.045 | 0.036 |
| none:mipt | 0.049 | 0.045 | 0.037 | 0.035 | 0.043 | 0.049 | 0.062 | 0.036 |
| none:random | 0.031 | 0.034 | 0.055 | 0.060 | 0.040 | 0.064 | 0.055 | 0.046 |
| none:seq_maximin | 0.033 | 0.031 | 0.036 | 0.036 | 0.045 | 0.053 | 0.050 | 0.031 |
| qrf:max_variance | 0.056 | 0.076 | 0.062 | 0.060 | 0.050 | 0.067 | 0.063 | 0.067 |

## Multi-fidelity arm (E11_mf, 1798 fits): the free scalar model as the low fidelity

Relative RMSE of t_fem (geometric mean over splits); ratio to GP HF-only on the same split and n_H.

| method | 20 | 40 | 60 | 140 |
|---|---|---|---|---|
| nargp | 0.2170 | 0.1619 | 0.1481 | 0.1327 |
| cv_select | 0.2033 | 0.1713 | 0.1496 | 0.1328 |
| ar1_rhox | 0.1869 | 0.1681 | 0.1526 | 0.1331 |
| ar1_cokriging | 0.1980 | 0.1653 | 0.1500 | 0.1332 |
| hf_only | 0.2096 | 0.1796 | 0.1528 | 0.1335 |
| hierarchical_kriging | 0.2014 | 0.1808 | 0.1632 | 0.1346 |
| hf_only[smt_krg] | 0.2027 | 0.1722 | 0.1497 | 0.1354 |
| smt_mfk[eval_noise] | 0.1914 | 0.1714 | 0.1562 | 0.1363 |
| mf_nn | 0.1823 | 0.1592 | 0.1530 | 0.1376 |
| mf_transfer_nn | 0.1806 | 0.1570 | 0.1508 | 0.1378 |
| space_mapping | 0.2021 | 0.1776 | 0.1654 | 0.1437 |
| feature_aug | 0.2836 | 0.2027 | 0.1723 | 0.1455 |
| smt_mfk | 0.2432 | 0.2131 | 0.1974 | 0.1461 |
| bridge_add | 0.2094 | 0.2072 | 0.1891 | 0.1568 |
| ar1_cokriging[all switches] | 0.2298 | 0.2192 | 0.2134 | 0.2102 |

Ratio to GP HF-only:

|  | 20 | 40 | 60 | 140 |
|---|---|---|---|---|
| nargp | 1.04 | 0.902 | 0.969 | 0.994 |
| cv_select | 0.97 | 0.954 | 0.979 | 0.995 |
| ar1_cokriging | 0.944 | 0.92 | 0.981 | 0.998 |
| ar1_rhox | 0.892 | 0.936 | 0.998 | 1 |
| hierarchical_kriging | 0.961 | 1.01 | 1.07 | 1.01 |
| hf_only[smt_krg] | 0.967 | 0.959 | 0.98 | 1.01 |
| smt_mfk[eval_noise] | 0.913 | 0.954 | 1.02 | 1.02 |
| mf_nn | 0.87 | 0.886 | 1 | 1.03 |
| mf_transfer_nn | 0.862 | 0.874 | 0.987 | 1.03 |
| space_mapping | 0.964 | 0.989 | 1.08 | 1.08 |
| feature_aug | 1.35 | 1.13 | 1.13 | 1.09 |
| smt_mfk | 1.16 | 1.19 | 1.29 | 1.09 |
| bridge_add | 0.995 | 1.15 | 1.24 | 1.17 |
| ar1_cokriging[all switches] | 1.1 | 1.22 | 1.4 | 1.58 |

Share of splits better than GP HF-only:

|  | 20 | 40 | 60 | 140 |
|---|---|---|---|---|
| ar1_cokriging | 0.47 | 0.53 | 0.40 | 0.53 |
| ar1_cokriging[all switches] | 0.33 | 0.10 | 0.03 | 0.00 |
| ar1_rhox | 0.57 | 0.40 | 0.43 | 0.50 |
| bridge_add | 0.33 | 0.27 | 0.20 | 0.17 |
| cv_select | 0.27 | 0.33 | 0.30 | 0.43 |
| feature_aug | 0.20 | 0.20 | 0.20 | 0.17 |
| hf_only[smt_krg] | 0.50 | 0.37 | 0.30 | 0.40 |
| hierarchical_kriging | 0.43 | 0.47 | 0.27 | 0.47 |
| mf_nn | 0.67 | 0.63 | 0.40 | 0.20 |
| mf_transfer_nn | 0.63 | 0.63 | 0.43 | 0.33 |
| nargp | 0.57 | 0.73 | 0.63 | 0.67 |
| smt_mfk | 0.30 | 0.13 | 0.10 | 0.13 |
| smt_mfk[eval_noise] | 0.53 | 0.43 | 0.33 | 0.40 |
| space_mapping | 0.53 | 0.30 | 0.37 | 0.20 |

Pilot-r² rule (co-kriging if r² ≥ t, else HF-only):

|  | uses_MF | ratio |
|---|---|---|
| r² ≥ 0.5 | 1 | 0.961 |
| r² ≥ 0.8 | 0.992 | 0.959 |
| r² ≥ 0.9 | 0.825 | 0.982 |
| r² ≥ 0.95 | 0.217 | 0.996 |
| r² ≥ 0.99 | 0 | 1 |

cv_select's choices (share):

| nH | ar1_cokriging | bridge_add | hf_only | hierarchical_kriging | nargp |
|---|---|---|---|---|---|
| 20 | 0.27 | 0.07 | 0.37 | 0.10 | 0.20 |
| 40 | 0.30 | 0.03 | 0.37 | 0.03 | 0.27 |
| 60 | 0.27 | 0.00 | 0.37 | 0.10 | 0.27 |
| 140 | 0.23 | 0.00 | 0.27 | 0.13 | 0.37 |

The free scalar model alone: relative RMSE 0.362.
