# Bug & Methodology Tracker

Defects in the **thesis surrogate study** (code: `COMPASS/compass/surrogate/`, write-up:
`Maters-Project-V3/chapters/Appendix_Spline_Study.tex` + `chap_12_modeling_framework.tex` §"Surrogate Modeling Strategy")
and, later, in this paper's own code.

The thesis repo is **read-only** — nothing here is fixed there. Each item is either fixed in the new study code
(`SurrogatePaper/code/`) or turned into a stated limitation in the paper.

Severity: **S1** could change a headline conclusion · **S2** biases a number or weakens a claim · **S3** cosmetic/documentation.
Status: `open` · `fixed-in-new-code` · `paper-limitation` · `wontfix`.

| ID | Sev | Status | Short title |
|----|-----|--------|-------------|
| B-01 | S1 | **verified (E1)** | Canonical CV scored against noisy targets: true errors 2–4× smaller than published; rankings unchanged (Spearman 0.91–0.99); method gaps were *understated* (GP vs GBT on smooth 1.2× → 2.4×). Conclusion holds, effect sizes corrected |
| B-02 | S1 | open | Pure max-variance GP scout ≈ a space-filling design; the control is i.i.d. random, not LHS/Sobol |
| B-03 | S1 | open | Scouts only tested with a GP deliverable (cross-combination confound) |
| B-04 | S1 | open | Optimizer performance on the surrogate never measured |
| B-05 | S2 | open | lin/log target picked per cell by **test-fold** error (selection on test data) |
| B-06 | S2 | open | Noise-floor estimator (2nd differences) overstates noise by ≈1.65× plus curvature |
| B-07 | S2 | open | `nn_committee` in code ≠ `nn_committee` in thesis text |
| B-08 | S2 | addressed for canonical tables (E1, 30 seeds) | 8 seeds → low statistical power; scout tables still pending (E5) |
| B-09 | S2 | open | Canonical surfaces: 3-D only, mild features, one noise level, one n |
| B-10 | S2 | open | Upscaling: only one grid size (12³), one interpolant; "B-spline" is `RegularGridInterpolator(cubic)` |
| B-11 | S2 | open | GBT-vs-GP real-cache ranking has no CI/test, yet drives the "GBT is interesting" claim |
| B-12 | S2 | open | Scout GP and deliverable GP use different hyperparameter-restart settings |
| B-13 | S3 | open | Thesis says canonical inputs are "LHS-like"; code draws i.i.d. uniform |
| B-14 | S3 | open | Speed table measured at one training size (n = 200); GP cost scales with n |
| B-15 | S3 | open | Production held-out comparison (Table `real_heldout_final`) is a single run |
| B-16 | S2 | open | Committee scouts: 4 bootstrap members; GBT spread is piecewise-constant → many ties |

---

## B-01 · Canonical CV scored against noisy targets (S1)

**Where:** `COMPASS/compass/surrogate/study.py:117-136` (`_canon_cell`) → `benchmark.py:74-91` (`cv_folds`).
`C.sample(s, n, noise=0.03)` returns noisy `y`; `cv_folds` scores held-out folds against that same noisy `y`.

**Effect:** The expected CV MSE is `E‖f − m‖² + σ²` (see MATHEMATICS §2.3). With σ = 3 % relative noise, no model can
score below ≈3 %. The thesis table shows GP at 3.0–3.2 % on 5 of 6 surfaces — i.e. **GP sits at the noise floor
and the ranking is compressed into the gap above it**. "GP was best everywhere, even where expected to lose"
(Appendix, Tables canonical_a/b) is at least partly this artifact. The scout study (`adaptive.py:137-139`) does score
against clean truth, so it is not affected.

**Fix (new code):** score every canonical experiment against the **noise-free** truth on a large independent test set
(≥ 10⁴ points, or quadrature for integrated error); report noisy-CV only as the "what a practitioner sees" column.

## B-02 · Max-variance scout is close to a space-filling design; control is weak (S1)

**Where:** `adaptive.py:46-53` (GPVarianceScout), `adaptive.py:91-96` (RandomScout).

For a GP with fixed hyperparameters the posterior variance does **not depend on observed y** — only on X. Greedy
max-variance is then a sequential space-filling (maximin-like) design. y-dependence enters only through the
hyperparameter refit each round (ARD length-scales). So "GP scout beats random by 44 %" may largely be
"space-filling beats i.i.d. random", which is well known (Koksma–Hlawka; LHS literature).

**Fix:** add non-adaptive space-filling controls of equal budget: LHS, maximin-LHS, Sobol', Halton, and sequential
maximin (no model). Add a "frozen-hyperparameter GP variance" ablation to separate the space-filling effect from the
y-adaptive effect. Only adaptivity that beats Sobol'/maximin is a real scouting benefit.

## B-03 · Scout × deliverable cross-combinations never tested (S1)

**Where:** `adaptive.py:20-22` — "the deliverable is a GP, the same for every scout".
The user's point: the GBT committee scout was judged on how well its points served a GP, not a GBT. A scout chooses
points that reduce *its own* uncertainty; the natural pairing is scout-family = deliverable-family.

**Fix:** full factorial scout ∈ {…} × deliverable ∈ {…}, reporting the diagonal (native) and off-diagonal (cross)
separately. Also the thesis future-work item (native UQ per family: RF/GBT/NN ensembles, NGBoost, quantile forests,
conformal).

## B-04 · Optimizer performance never measured (S1)

The thesis selected the surrogate by global accuracy and assumed the most accurate surrogate gives the best optimum.
Known counter-evidence: Eggensperger et al. 2015 (RF surrogates preserve optimizer rankings better than GP);
Williams & Cremaschi 2021 (best-for-approximation ≠ best-for-optimization); Jin 2011 (rank preservation matters more
than accuracy for EAs). **Fix:** measure the true-function regret of the optimizer's answer, for several optimizer
types (see PLAN Phase 4).

## B-05 · Target transform chosen on the test folds (S2)

`study.py:122-134` evaluates lin and log, then keeps the one with the better mean **held-out** error. This is model
selection on test data → optimistic by the max of two noisy estimates. **Fix:** nested CV, or fix the transform a priori,
or report both.

## B-06 · Noise-floor estimator biased high (S2)

`benchmark.py:230-242`: median |Δ²y| / median(y) along R at fixed (p, T). For i.i.d. noise of std σ,
Δ²ε has std √6·σ and median |Δ²ε| ≈ 0.674·√6·σ ≈ 1.65σ. Curvature of the true surface adds further.
Grouping by `round(p,1)` and `round(T,1)` assumes a structured grid. The "~12 % noise floor" quoted in the thesis is
therefore an over-estimate (true σ perhaps ~7 %). **Fix:** use replicate-free estimators (Rice/difference-based with the
√6 correction, or GP nugget MLE, or nearest-neighbour Gasser–Sroka–Jennen), and state it as an estimate with CI.

## B-07 · `nn_committee` implementation does not match the thesis text (S2)

Thesis Appendix: `nn_committee` uses "`nn`'s five-member bootstrap-trained deep ensemble" (torch).
Code `adaptive.py:85-88`: `rom = "mlp"` (sklearn MLPRegressor), `n_members = 4` inherited from `_CommitteeScout`.
Also the thesis notes `nn` silently disappears without torch (Python 3.13). Documentation bug; the reported numbers
are for 4 sklearn MLPs.

## B-08 · Low statistical power (S2)

8 seeds per cell. Wilcoxon signed-rank with n = 8 has a minimum two-sided p of 0.0078; the Benavoli posteriors in the
table take only values in {0.1, 0.2, 0.5, 0.8, 0.9}. Many "not significant" results are under-powered.
**Fix:** ≥ 30 seeds (cheap on analytic surfaces), common random numbers across methods, Friedman + Nemenyi /
critical-difference diagrams, hierarchical Bayesian comparison across surfaces, effect sizes.

## B-09 · Canonical surface set too narrow (S2)

Six hand-built 3-D surfaces at one n = 140 and one 3 % noise. Feature amplitudes are mild (e.g. knee active only in
R < 45 mm). No dimension scaling, no multimodal/valley/plateau classes, no discontinuity in value
(the "cliff" is a smooth logistic with slope 14). **Fix:** standard suites (Surjanovic–Bingham VLSE, BBOB/COCO, Jamil–Yang)
classified by landscape features, swept over d, n, noise.

## B-10 · Single upscaling configuration (S2)

`strategies.py:359-397`: 12 points per axis, `RegularGridInterpolator(method="cubic")`, grid bounded by training
min/max with clipping. Not the CasADi B-spline that the optimizer actually uses. Grid resolution was not swept, so
the claim "gp_bspline matches gp" holds for this grid only. **Fix:** sweep grid size, interpolant (linear, cubic
tensor, not-a-knot B-spline, smoothing P-spline, MBA, THB, Smolyak sparse grid, Chebyshev), and measure derivative
error too.

## B-11 · GBT ranking on real cache unsupported by statistics (S2)

Table `cv_full`: GBT 11.3 % vs GP 12.7 %, single 5-fold CV, no CI; footnote says "qualitatively robust". This is the
result Alonso/Needels found interesting, so the paper must re-establish it with repeated CV, CIs, and a clean
explanation (see STUDY §H3).

## B-12 · Scout vs deliverable hyper-parameter settings differ (S2)

Scout GP: `make("gp")` → 4 restarts. Deliverable GP in the scout study: `_FAST_GP = dict(restarts=1)`
(`study.py:161`). The scout and the model it is meant to serve are fit differently.

## B-13 · "LHS-like" claim vs i.i.d. uniform sampling (S3)

`canonical.py:122-134` docstring says "LHS-like"; code is `rng.uniform`. Same for `grid_pool`.

## B-14 · Speed table at one n (S3)

`study.py:395-` fits at n = 200. GP prediction is O(n) per point (mean) and O(n²) (variance); spline is O(1).
The 19–32× speed-up is n-dependent. **Fix:** report cost curves vs n, and include fit time and simulation cost.

## B-15 · Single-run production comparison (S3)

Appendix Table `real_heldout_final` is one trajectory (stated honestly in the thesis). Re-run with seeds.

## B-16 · Committee scout details (S2)

4 bootstrap members is a very small committee (std estimate from 4 samples has ~35 % relative error). Tree-ensemble
predictions are piecewise constant, so member spread is constant over cells and `np.argmax` resolves ties by pool
order. **Fix:** ≥ 10–20 members, or native estimators (infinitesimal jackknife for RF, NGBoost, quantile regression
forests), tie-breaking by distance to existing points.

---

## Math 796 HW1 optimizer comparison (prior work reused as baseline)

Source: `data/reference/math796_hw1/HW1_script.m`, report `MATH_796_HW_1.pdf`. Not thesis defects, but they limit
reuse of those numbers in the paper; the paper re-runs the optimizer study in Python.

| ID | Sev | Status | Issue |
|----|-----|--------|-------|
| H-01 | S2 | open | Single start point x0 = (20, 30) for every function and optimizer (`evaluate_optimizers`), outside the standard VLSE domain of most functions (e.g. Rastrigin [−5.12, 5.12]²; Ackley [−32.8, 32.8]² is fine) → results mix "find the basin from far away" with "optimize". |
| H-02 | S2 | open | Unbounded problems for all solvers except `surrogateopt` ([−70, 130]²) → unequal problem definitions across optimizers. |
| H-03 | S2 | open | Normalised objective = f / min f found; with optima at 0 (or negative) this explodes (table shows 10³⁰) — use regret f − f* with the known f*, or log-regret. |
| H-04 | S3 | open | `rng default` → one seed; stochastic optimizers need ≥ 30 seeds with CIs. GA initial population is drawn but other stochastic solvers use defaults. |

---

## New-code bugs and design issues (`code/surr/`)

| ID | Sev | Status | Issue |
|----|-----|--------|-------|
| N-01 | S1 | fixed (wrapper) — must be used | **Centre-of-box optima.** Many VLSE optima sit at the box centre (Rastrigin, Ackley, sphere-likes). DIRECT samples the centre first and "solved" Rastrigin with regret 0 in the smoke test; space-filling designs also hit the centre. Fix: `problems.base.shifted(p, seed)` gives BBOB-style randomly shifted instances (±20 % of range); all optimizer and sampling experiments use shifted instances, one per seed. |
| N-02 | S2 | fixed | `mf_weak` pairs had r = 0.78/0.85 instead of 0.5: the discrepancy φ is itself correlated with f_H, so with b ≥ 0 the correlation cannot fall below corr(f_H, φ). Allowing b < 0 hits the target exactly (all pairs now r = 0.950 / 0.500). |
| N-03 | S3 | blocked (author) | TabPFN v2 weights require accepting the Prior Labs licence and an API key (`TABPFN_TOKEN`). The learner raises a clear error until then; it never prompts interactively. |
| N-04 | S3 | documented | `nargp` is the augmented-input approximation (one ARD Matérn GP on (x, f̂_L)) — scikit-learn has no active-dimension product kernels for the exact NARGP kernel k_x·k_f + k_δ. Exact version planned with gpytorch. |
| N-05 | S3 | documented | `mepe` uses exact leave-one-out refits only for n ≤ 40; above that a 3-NN residual proxy (cost). |
| N-06 | S2 | open | `gmdh` NRMSE 7.5 on rotated_ridge_d5 (n = 80) — extrapolation blow-up of composed quadratics. Check whether external-criterion split or missing regularisation is the cause before reporting it as a property of GMDH. |
| N-07 | S3 | open | `kan` under-performs on smooth 2-D (NRMSE 0.16 vs GP 0.002) — tune grid size / epochs / early stopping before E2 so KAN gets a fair configuration (STUDY_PLAN principle 3). |
| N-08 | S3 | open | `bridge_mult` explodes (NRMSE 39–48) when f̂_L crosses or nears zero — genuine weakness of the ratio target (same singularity as the thesis TMF with t_scalar → 0), but the shift heuristic should be documented in the paper. |
| N-10 | S2 | fixed (2026-10-07: SMT shard passed the install check and is running) | Kaggle offline install: `smt==2.15.0` fails with ResolutionImpossible. Cause: every `pydoe` 1.x (SMT needs ≥1.0, <2) declares `numpy>=2.2.6`, but the image has numpy 2.1.3. pydoe is pure Python and SMT uses it only for LHS, so the kernel now falls back to installing pydoe and smt with `--no-deps` and checks it with a 20-point KRG fit (printed in the log). Until a shard log shows `no-deps fallback ok`, E3 runs `--skip-learners smt_krg,smt_kpls` on Kaggle. Caution: `_done_keys` counts `error` records as done, so a broken SMT install on a shard would silently mark its SMT tasks finished. Verify before including SMT. |
| N-11 | S3 | noted | Kaggle shards use the image's numpy 2.1.3 / xgboost 3.4.1 / torch 2.11 (laptop: numpy 2.5.3, torch 2.14); scikit-learn is matched (1.9.1). Versions are recorded per shard; E1 cross-check of one cell (GP, smooth) agrees with the laptop. |
| N-12 | S2 | fixed | **Tuning overhead dominated the compute budget (E0 v1):** PRESS ensemble 120–245 s/fit (CV of members incl. XGBoost's grid search), PPR ~100 s at any n (GCV spline inside Nelder–Mead), XGBoost 13–22 s at n = 100 (15-fit grid), deep ensemble up to 3000 Adam epochs, GP 3 restarts. Fixes, stated in the paper as the common tuning budget: GP 1 restart; tree learners 3-fold grid; XGBoost 200 trees, lr 0.08; deep ensemble trained full-batch with L-BFGS (more accurate *and* cheaper, STUDY smoke results); PPR direction refinement with a fixed-knot LSQ spline (GCV spline only for the final ridge functions); PRESS ensemble with fixed-config members (GP, TPS, RSM, CatBoost), 3-fold. Speed-ups 5–200× with equal or better NRMSE (d = 5, n = 100/500). E0 re-run as v2; v1 kept in `results/raw/E0_timing_v1/`. |
| N-13 | S2 | fixed | PPR raised `ValueError: ill-posed` at n ≥ 500 (SciPy GCV smoothing spline). Large n is now binned to 200 quantile bins before the final smoother, with a fixed-penalty fallback. `cs_fourier` at d = 10 built a 59 049-term basis (infeasible); for d > 5 the basis is now ‖k‖₁ ≤ 2. |
| N-14 | S1 | diagnosed 2026-10-11 | GP vs KRR/trees on `gp_draw`. `code/analysis/n14_gp_draw.py` compares each learner with an oracle GP given the true kernel (product Matérn-5/2, ℓ = 0.3); output in `results/N14_gp_draw.txt`. Two separate causes. **(a) Probe:** `gp_draw_d10` cannot be learned at n ≤ 500. Even the oracle GP gets NRMSE 0.98–0.995, so every learner is near the constant predictor and the d = 10 tie says nothing about GPs. ℓ = 0.3 per dimension is too rough in 10-D; scale ℓ with d or drop the probe from conclusions. **(b) GP fitting:** with the E3 setting (1 restart, N-12), ML-II sometimes stops at a bad local optimum. Either ℓ collapses to ≈ 0 (gp_draw_d2, n = 200: NRMSE 0.90–0.99), or signal is fitted as noise (noise ≈ 0.03; n = 500: 0.164 vs 0.008 at the good optimum). 5 restarts fix 3 of the 4 bad fits that reach a different optimum. Across E3, 2–9 % of GP-family fits are > 2× worse than the best of KRR/TPS on the same data (gp 4.4 %, gp_se 8.5 %, as_gp 6.1 %, hetgp 2.2 %), a proxy for such failures. The E3 GP results therefore understate GP accuracy, and GP-vs-tree margins are conservative. With d = 5 data the GP is near the oracle (0.455 vs 0.443), and KRR also matches it. |
| N-09 | S3 | noted | Optimizer budgets are enforced between multistarts, so IPOPT and trust-constr can overshoot by one local run (e.g. 662 / 600). Regret is reported against *actual* evaluations. |
| N-15 | S1 | fixed | **E3 Kaggle wave 1 ran nothing.** The shard archive held `code/` but not `results/E2a_shortlist.json`, which `exp_E3_learners` reads, so all 5 shards died after 40 s with `FileNotFoundError`. The kernel ignored the runner's exit code, so Kaggle reported COMPLETE, and `pull_results.py` then downloaded each shard's whole unpacked project tree. Fixes: `push_shards.py` ships `results/*_shortlist.json`, and the kernel raises on a non-zero runner exit (status ERROR). `pull_results.py` downloads only `*.jsonl`/`*.log` (logs kept in `results/kaggle_logs/`). `waves.py` stops after a wave that makes no progress instead of re-pushing. |
| N-16 | S2 | fixed | **Local runs ignored memory.** 10 workers × SMT kriging at n = 1000 (measured peak RSS, d = 10: 0.52 GB at n = 200, 0.76 GB at n = 500; n = 1000 runs past the 600 s timeout) on the 16.8 GB laptop drove it into swap on 2026-10-04, and the C: drive then filled (cause not identified). pebble on Windows also failed to kill a timed-out worker (`RuntimeError: Unable to terminate PID`), killing the pool thread. Fixes: `runner._memory_capped_workers` limits workers to (free RAM − 2 GB) / per-task peak (`MEM_GB`: 2 GB for CAP1000 learners and `treed_gp`, otherwise 0.5 GB), and the run stops cleanly when free disk drops below `--min-free-disk-gb` (5 GB). The pebble kill failure is still open (Windows only). |
| N-17 | S2 | fixed | **Wave driver quit on a network drop.** During a DNS outage on 2026-10-07, `kaggle kernels status` returned nothing. `waves.wait_all` read "not RUNNING" as finished, the pull failed, and the no-progress check stopped the SMT driver while its kernel kept running. Fix: only COMPLETE/ERROR/CANCEL count as finished, and failed status calls count as still running. A restarted driver first waits for its own running shards and pulls them, then pushes, so a restart never overwrites a running kernel. Still open: a network failure in the middle of `push_shards` crashes the driver (restart it; resume is safe). |
| N-18 | S1 | fixed | **Drivers died with the Claude app, and the restart could bury results.** Drivers started from the app's shell (even detached) were killed with its Windows job object on 2026-10-07. The main driver died mid-push (nothing pushed); the SMT driver died after its shard finished but before the pull. A restarted driver only waited for *running* shards, so it would have pushed over the unpulled SMT output. Fixes: on startup a driver always waits for, then pulls, every finished shard of its track before pushing (status is running/done/missing/unknown; unknown is never read as finished). `pull_results.py` skips shard files already pulled (same name and size), so re-pulls add nothing. `ensure_tracks.py` starts drivers through WMI (parent: WmiPrvSE), outside any app's job. Verified: the SMT shard's 281 records were pulled and backed up before the next push. Drivers still stop on logoff or reboot; rerun `ensure_tracks.py`. |
| N-19 | S3 | open | `mc_dropout` gradient NRMSE 519 in E2a (other nets ≈ 0.8). Prediction averages 50 forward passes with *live* dropout masks, so the default central-difference `grad` subtracts two independent random predictions. Accuracy is unaffected. Fix before any gradient or optimizer use: fixed dropout masks per `predict` call (seeded), or analytic gradients through the averaged passes. |
| N-20 | S3 | fixed | **Console windows popping up over the author's work.** The auto-start task runs pythonw (no console), so every child (powershell, kaggle.exe, python dry runs, email report) opened a new window, and WMI-launched drivers had visible windows. Fix: `code/cluster/quiet.py` adds CREATE_NO_WINDOW to every child process of the driver scripts; WMI launches use ShowWindow = 0, so children inherit a hidden console. The driver's dry-run count now retries instead of crashing (IndexError seen 2026-10-13). |
| N-21 | S1 | fixed | **f\* table lost.** `fstar_table.py` overwrote its JSON in place; the process died during a save (2026-10-12 15:05, likely low memory) after 490 of 774 refinements, leaving a 0-byte file, and the OneDrive mirror then copied the empty file. Fix: atomic save (temp file, `.bak` of the last good table, then swap); refuses to start from an empty or unreadable table. Recomputed from scratch on 2026-10-13. |
| N-22 | S2 | fixed | **E12 ran on one worker.** The memory cap took the largest per-task estimate (2 GB for all CAP1000 learners, extrapolated from SMT kriging). Measured peaks at n = 1000, d = 10: GP family 0.45 GB, networks 0.35, rational 0.11. Estimates now 0.6 GB (2 GB kept for SMT kriging and treed GP); E12 runs 3 workers at ~4 GB free. |
| N-23 | S3 | open (documented) | **Kaggle and laptop give slightly different fits for some learners.** Re-running stored Kaggle E3 records on the laptop reproduces most learners exactly, but CART and MARS differ in the 3rd–4th digit (e.g. NRMSE 0.3355 vs 0.3359): same code, different numpy/BLAS builds (tie-breaking in tree splits, pruning passes). Old and new runner give identical numbers on the same machine, so the 2026-10-25 E4 hooks changed nothing (`code/tests/test_runner_unchanged.py`). Results are compared within a platform per cell where it matters; the effect is far below seed-to-seed spread. |
| N-24 | S1 | fixed | **E8 Kaggle run failed every task (N-15 again).** `task_e8` and `task_e15` read `results/fstar_table.json`, but `push_shards.py` shipped it only for Efstar/E9 experiments. All 7 840 E8 tasks errored in ~1 s (2026-11-08). Error records count as done, so the track read "finished" and E5 started behind it. Fixes: the f\* table ships with every experiment. After each wave (and at startup) `waves.check_errors` stops a track whose records are > 50 % errors and leaves `results/raw/<exp>/BROKEN.txt`. `remaining()` then reports the track unfinished, so later tracks wait. The failed records are kept in `results/raw/E8_upscale/failed_run_1/` (not read by the runner; `pull_results.py` now looks in subfolders so it does not re-pull them). E8 is re-queued after E9b, ahead of E15. Class: an input file read on Kaggle but not shipped. One shipping list, and the error guard catches the next one. |
| N-25 | S2 | fixed | **Finished tracks looped on Kaggle's rate limit, and their errors went unlogged.** Every finished track stayed in `ensure_tracks.TRACKS` and re-pulled its old kernels at each start. Four of them (E6, E8, E5, E14) retried every 10 min and hit `429 Too Many Requests` 50–73 times each, holding back the E5 and E14 results for ~12 h (2026-11-09). The pull output never reached the driver log, so the failures were silent. Fixes: finished tracks removed from TRACKS. `waves.until_ok` captures the child's output and logs the return code and the last lines. `stop_tracks.py` no longer crashes on a process that has already exited (one crash left duplicate drivers). |
| N-26 | S3 | fixed | **Later waves put all the leftover work on one shard.** Shards split tasks by key hash over the whole experiment, so when one shard of wave 1 never started, wave 2 gave its 3 253 tasks to the same shard and the other four sat idle (E6, 2026-11-07, ~9 h on one kernel). When a resume list is shipped, the runner now splits the unfinished tasks by position (`code/tests/test_shard_split.py`). |
| N-27 | S2 | fixed | **E6 `feature_aug` was NARGP under another name.** `task_e6` passed `base="gp"` to every MF method, which overrode `FeatureAug`'s default XGBoost, so `feature_aug` fitted a GP on (x, f̂_L), the same model as `nargp`. Its first-run results matched NARGP's to every printed digit. Every other method's default base is gp, so they are unaffected. Fix: base is passed only when a config sets one. The 1 620 `feature_aug` records are in `results/raw/E6_mf/set_aside_feature_aug_was_nargp/` (`code/cluster/set_aside.py`), and the tasks are re-queued as track `e6fa` after E9b. |
| N-28 | S1 | fixed (E5x) | **E5's model-based scouts picked bunched batches.** `task_e5` adds d points per round, but every batch member was scored with the same unrefitted scout (the docstring promised a kriging-believer fill). Only the model-free rules (LOLA, maximin, random) saw the batch so far. Max-variance, IMSE, EIGF, MEPE and the committee scouts therefore took d neighbouring points around one peak: in a 2-D test the closest pair in a batch was 0.009 apart, against 0.22 with the believer refit (`code/tests/test_e5x_e6x.py`). This biases E5 against every model-based scout, and is a likely cause of the 1.08× (GP variance) and 1.6–1.7× (tree committees) results. Fix: `batch="kb"` refits the scout on the fantasised batch (Ginsbourger et al. 2010). A GP keeps its kernel, which is the exact posterior update (tested against v σ²/(v+σ²)); other scouts are refitted. E5's records keep their keys and the old behaviour. E5x re-runs every model-based scout with the believer. |
| N-29 | S2 | open | **E9b `ego_bootstrap` vs `ego` is confounded.** Besides the bootstrapped kriging variance, `managed.ego_bootstrap` picks the next point from 300 fresh Sobol' candidates with no local polish, while `ego` uses 2 000 candidates and L-BFGS-B on the top 3. The 31× worse regret at 50d (E9b report §5) therefore cannot be attributed to the bootstrap variance. Needed control: plain EGO with the same 300-candidate, no-polish acquisition on the same subset (d ≤ 5, instances 0–4). Until then, report ego_bootstrap only with this caveat. |
| N-30 | S1 | open | **Our AR(1) co-kriging is far weaker than SMT's MFK, which implements the same model.** At matched cost, `smt_mfk` is 0.28× SMT kriging on HF points only (the MF effect), while our `ar1_cokriging` is 0.91× our GP (E6 report §1b). The model is the same recursive AR(1) (Le Gratiet & Garnier 2014), so implementation choices dominate. Candidates: kernel (our Matérn-5/2 vs SMT's squared exponential, which suits these smooth pairs), SMT's polynomial trend, one ML-II restart in our LF and discrepancy GPs, and ρ found by a bounded 1-D search. Check on a few cells by swapping each choice; until then, report "implementation matters as much as method" and do not rank AR(1) against MFK as methods. The 114 `smt_mfk` timeouts (largest n_L) are excluded, which flatters it slightly. |
| N-31 | S3 | fixed | **R-AIR stalled for two days on `pce_lars`.** `pce_lars` timed out (900 s) on all 172 R-AIR fits it ran (3 targets × 3 settings). On Windows a timed-out pebble worker cannot be killed (N-16), so the pool hung until the queue's 70-min watchdog ended the run. Each restart reached the same `pce_lars` tasks first, giving 10 records in two days (2026-11-17..19). Fix: the E4_rair step skips `pce_lars` (`local_queue.py`). The last 8 tasks (Payload_Weight_Fraction, balanced, seeds 12–19) are not run, and `pce_lars` is reported as infeasible on R-AIR (the aircraft inputs give a basis too large for the cap). |
| N-32 | S2 | fixed | **The laptop queue never left E4_rair.** Its done-check dry run ignored the step's `--skip-learners pce_lars` (N-31), so the 8 skipped tasks kept R-AIR "unfinished", and E11 never started (2026-11-19..26, a week of idle laptop). The check now passes the step's own learner filters. |
| N-33 | S3 | fixed | **E11 ran on one worker.** The runner sizes its pool from the largest per-task memory estimate among all pending tasks, and SMT kriging's 2 GB figure (n = 1000, d = 10) applied to R-FEA's small fits (n ≤ 498, d ≤ 4). With 2.2 GB free (the author's apps use ~6 GB), that left 1 worker and about 10 results per hour (2026-11-29..30). Estimates for tasks with n ≤ 500 are now capped at 0.8 GB (measured smt_krg peak at n = 500, d = 10: 0.76 GB). Free RAM still limits the pool: each GB freed adds about one worker. |
