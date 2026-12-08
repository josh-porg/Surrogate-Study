# Spline mixed model of E9 (21724 cells, 16 methods, 38 problems)

Random intercepts for problem and method within problem; REML. Compare with M1 (linear slopes) in LMM_E9_report.md.

|  | M0 (method main effects) | M2 (+ method × (logN, bs(logd, df=3), S)) |
|---|---|---|
| sigma2_problem | 27.92 | 21.88 |
| sigma2_method_x_problem | 5.512 | 5.54 |
| sigma2_residual | 21.12 | 21.01 |

- Nonlinear method trends explain 0.0% of σ²_MP (raw -0.5%).
- Problem category has no predictive value for the remaining method:problem effects of unseen problems (LOPO CV R² = -0.20).
- Log-likelihoods (REML): M0 -64709.4, M2 -64487.2; 96 fixed effects; 14 s.
