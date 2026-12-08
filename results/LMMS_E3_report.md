# Spline mixed model of E3 (57356 cells, 41 methods, 82 problems)

Random intercepts for problem and method within problem; REML. Compare with M1 (linear slopes) in LMM_E3_report.md.

|  | M0 (method main effects) | M2 (+ method × (bs(logN, df=4), bs(logd, df=3), S)) |
|---|---|---|
| sigma2_problem | 0.9429 | 0.9358 |
| sigma2_method_x_problem | 0.5943 | 0.4943 |
| sigma2_residual | 1.006 | 0.7767 |

- Nonlinear method trends explain 16.8% of σ²_MP (raw 16.8%).
- Problem category explains a further 12.3% of the remaining method:problem effects for unseen problems (leave-one-problem-out CV on the M2 BLUPs).
- Log-likelihoods (REML): M0 -85786.9, M2 -78627.9; 410 fixed effects; 270 s.
