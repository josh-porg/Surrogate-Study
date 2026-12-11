# Sizing test problems: do they reproduce R-FEA?

Relative RMSE of y on 2000 test points, mean over 10 seeds; learners fit log y on Sobol' designs.

## Solver artefacts (1024 Sobol' points; GP nugget from an ML Matérn-5/2 fit on 500 of them)

|  | jitter sd (log) | jitter share of var | tied values | GP nugget / jitter var |
|---|---|---|---|---|
| sz_vessel | 0.055 | 0.00457 | 0.263 | 0.95 |
| sz_panel | 0.0374 | 0.00655 | 0.152 | 5.02 |
| sz_pipe_d | 0.0261 | 0.00176 | 0 | 1.09 |
| sz_pipe_c | 0.00301 | 9.08e-06 | 0 | 1.85 |

## Learners, scored against the observed output

|  | catboost | ens_press | extratrees | gp | hetgp | rbf_tps | smt_krg | xgb | best |
|---|---|---|---|---|---|---|---|---|---|
| ('sz_panel', 60) | 0.117 | 0.103 | 0.104 | 0.0924 | 0.0932 | 0.122 | 0.094 | 0.121 | gp |
| ('sz_panel', 140) | 0.0987 | 0.0926 | 0.0937 | 0.086 | 0.0866 | 0.104 | 0.0864 | 0.102 | gp |
| ('sz_panel', 500) | 0.0864 | 0.0849 | 0.0845 | 0.0818 | 0.081 | 0.0883 | 0.0816 | 0.0882 | hetgp |
| ('sz_pipe_c', 60) | 0.122 | 0.0141 | 0.147 | 0.00741 | 0.00725 | 0.0288 | 0.00685 | 0.141 | smt_krg |
| ('sz_pipe_c', 140) | 0.0557 | 0.00926 | 0.1 | 0.00599 | 0.00559 | 0.0174 | 0.00566 | 0.0798 | hetgp |
| ('sz_pipe_c', 500) | 0.0251 | 0.00656 | 0.0616 | 0.00452 | 0.00472 | 0.00831 | 0.00476 | 0.0444 | gp |
| ('sz_pipe_d', 60) | 0.0614 | 0.0312 | 0.0745 | 0.0313 | 0.0314 | 0.0324 | 0.0309 | 0.0699 | smt_krg |
| ('sz_pipe_d', 140) | 0.0417 | 0.029 | 0.059 | 0.0288 | 0.029 | 0.0297 | 0.0287 | 0.047 | smt_krg |
| ('sz_pipe_d', 500) | 0.0319 | 0.0277 | 0.039 | 0.0279 | 0.0281 | 0.0282 | 0.0278 | 0.0341 | ens_press |
| ('sz_vessel', 60) | 0.12 | 0.0763 | 0.153 | 0.0734 | 0.0745 | 0.0786 | 0.0737 | 0.152 | gp |
| ('sz_vessel', 140) | 0.0831 | 0.0671 | 0.108 | 0.0641 | 0.0651 | 0.0686 | 0.0652 | 0.107 | gp |
| ('sz_vessel', 500) | 0.0652 | 0.0615 | 0.0774 | 0.0588 | 0.0592 | 0.0609 | 0.0595 | 0.079 | gp |

## Learners, scored against the clean output

|  | catboost | ens_press | extratrees | gp | hetgp | rbf_tps | smt_krg | xgb | best |
|---|---|---|---|---|---|---|---|---|---|
| ('sz_panel', 60) | 0.117 | 0.104 | 0.104 | 0.0922 | 0.0929 | 0.122 | 0.0939 | 0.12 | gp |
| ('sz_panel', 140) | 0.0982 | 0.0925 | 0.093 | 0.0855 | 0.086 | 0.104 | 0.086 | 0.102 | gp |
| ('sz_panel', 500) | 0.086 | 0.0847 | 0.0838 | 0.0811 | 0.0803 | 0.0882 | 0.0809 | 0.0877 | hetgp |
| ('sz_pipe_c', 60) | 0.123 | 0.0142 | 0.147 | 0.00727 | 0.00708 | 0.029 | 0.00665 | 0.141 | smt_krg |
| ('sz_pipe_c', 140) | 0.0559 | 0.00927 | 0.101 | 0.00582 | 0.00531 | 0.0176 | 0.00548 | 0.0798 | hetgp |
| ('sz_pipe_c', 500) | 0.0251 | 0.0065 | 0.0619 | 0.00427 | 0.00433 | 0.00833 | 0.00457 | 0.0443 | gp |
| ('sz_pipe_d', 60) | 0.0565 | 0.0179 | 0.0705 | 0.0178 | 0.0183 | 0.0199 | 0.0172 | 0.0653 | smt_krg |
| ('sz_pipe_d', 140) | 0.0331 | 0.0136 | 0.0535 | 0.0131 | 0.0135 | 0.0152 | 0.0129 | 0.0395 | smt_krg |
| ('sz_pipe_d', 500) | 0.019 | 0.0105 | 0.0298 | 0.0109 | 0.0116 | 0.0121 | 0.0109 | 0.0226 | ens_press |
| ('sz_vessel', 60) | 0.107 | 0.0541 | 0.141 | 0.0492 | 0.0506 | 0.0574 | 0.0496 | 0.142 | gp |
| ('sz_vessel', 140) | 0.0632 | 0.0399 | 0.0926 | 0.0341 | 0.0359 | 0.0421 | 0.0359 | 0.0925 | gp |
| ('sz_vessel', 500) | 0.0358 | 0.0293 | 0.0548 | 0.0223 | 0.023 | 0.0279 | 0.024 | 0.058 | gp |

## Multi-fidelity on sz_vessel (low fidelity: membrane formula, free; relative RMSE vs observed)

| method | 20 | 40 | 140 |
|---|---|---|---|
| ar1_cokriging | 0.113 | 0.0769 | 0.0616 |
| hf_only | 0.128 | 0.0894 | 0.0663 |
| nargp | 0.132 | 0.0863 | 0.0635 |
| smt_mfk | 0.154 | 0.115 | 0.0934 |
| smt_mfk[eval_noise] | 0.101 | 0.0761 | 0.0637 |

Ratio to the HF-only GP:

| method | 20 | 40 | 140 |
|---|---|---|---|
| ar1_cokriging | 0.879 | 0.859 | 0.929 |
| hf_only | 1 | 1 | 1 |
| nargp | 1.03 | 0.965 | 0.957 |
| smt_mfk | 1.2 | 1.29 | 1.41 |
| smt_mfk[eval_noise] | 0.788 | 0.851 | 0.961 |

## R-FEA-like clustered design (89 % of runs on five planes, partial grids, shared levels); test runs drawn at random from the pool or as whole held-out levels of the second input

|  | catboost | ens_press | extratrees | gp | hetgp | best |
|---|---|---|---|---|---|---|
| ('sz_panel', 60, 'level') | 0.148 | 0.12 | 0.123 | 0.106 | 0.103 | hetgp |
| ('sz_panel', 60, 'random') | 0.145 | 0.12 | 0.13 | 0.12 | 0.118 | hetgp |
| ('sz_panel', 500, 'level') | 0.0904 | 0.0877 | 0.0875 | 0.0825 | 0.0821 | hetgp |
| ('sz_panel', 500, 'random') | 0.0883 | 0.0853 | 0.0877 | 0.0811 | 0.0809 | hetgp |
| ('sz_vessel', 60, 'level') | 0.163 | 0.0782 | 0.158 | 0.0799 | 0.0807 | ens_press |
| ('sz_vessel', 60, 'random') | 0.146 | 0.0809 | 0.166 | 0.0869 | 0.086 | ens_press |
| ('sz_vessel', 500, 'level') | 0.0762 | 0.0613 | 0.0848 | 0.0584 | 0.0582 | hetgp |
| ('sz_vessel', 500, 'random') | 0.0674 | 0.0617 | 0.0802 | 0.0597 | 0.0597 | gp |
| ('sz_vessel_campaign', 60, 'level') | 0.162 | 0.0907 | 0.168 | 0.0937 | 0.0943 | ens_press |
| ('sz_vessel_campaign', 60, 'random') | 0.145 | 0.0905 | 0.159 | 0.0923 | 0.0934 | ens_press |
| ('sz_vessel_campaign', 500, 'level') | 0.0871 | 0.0722 | 0.0903 | 0.0703 | 0.0696 | hetgp |
| ('sz_vessel_campaign', 500, 'random') | 0.0743 | 0.0692 | 0.0824 | 0.0686 | 0.0686 | gp |

## Distance to R-FEA in the selector-feature space (rank among all E3 cells at that density)

| n | nearest E3 cell | its distance | sz_vessel | sz_vessel rank | sz_panel | sz_panel rank | sz_pipe_d | sz_pipe_d rank | sz_pipe_c | sz_pipe_c rank |
|---|---|---|---|---|---|---|---|---|---|---|
| 60 | rotated_ridge_d2 none 0.0 | 1.67 | 2.2 | 41 | 2.23 | 48 | 1.63 | 1 | 1.9 | 16 |
| 140 | rotated_ridge_d2 additive 0.1 | 0.959 | 1.52 | 18 | 1.77 | 31 | 1.34 | 7 | 1.39 | 11 |
| all | rotated_ridge_d2 additive 0.1 | 0.84 | 1.56 | 10 | 1.7 | 26 | 1.4 | 6 | 1.44 | 8 |
