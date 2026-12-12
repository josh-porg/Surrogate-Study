# Study Document — content for the paper

Holds everything the paper needs: framing, research questions, hypotheses, frameworks, the experimental design,
results as they arrive, and the outline. Math lives in MATHEMATICS.md (cited as M.x); references in SOURCES.md;
defects in BUGS.md (B-xx); schedule in PLAN.md.

---

## 1. Working title and pitch

**Working title:** *Accuracy Is Not the Objective: A Cross-Disciplinary Review and Global Study of Surrogate Pipelines —
Sampling, Learning, Multi-Fidelity Fusion, Upscaling and Optimization — for Expensive Engineering Analyses*

Alternative: *When Do Gradient-Boosted Trees Beat Gaussian Processes? A Factorial Study of Surrogate Pipelines from
Approximation Theory to Optimizer Regret.*

**Pitch (3 sentences).** Engineering surrogate practice is dominated by Gaussian processes, tabular machine learning is
dominated by tree ensembles, and in a thesis FEA study gradient-boosted trees out-predicted every GP variant on the
real data while losing on synthetic surfaces. We review surrogate, uncertainty, sampling, multi-fidelity, upscaling and
optimization methods across disciplines, then run a factorial study that varies surface class, dimension, budget,
noise, fidelity structure and cost, scout × deliverable pairing, upscaling, and optimizer type, scoring pipelines by
**true-function regret per unit simulation cost**. We give rules — backed by approximation theory and by
landscape features measurable from the initial design — for choosing a pipeline, and explain when and why the
"most accurate" surrogate is not the one that yields the best design.

**Audience:** aerospace MDO (Alonso, Needels — multi-fidelity GP / EGO people), computational statistics (computer
experiments), AutoML/tabular ML. Venue candidates: *AIAA Journal*, *Structural and Multidisciplinary Optimization*,
*Archives of Computational Methods in Engineering* (review + study format fits), *JCP*, *SIAM/ASA JUQ*.

## 2. What the thesis established (baseline, with caveats)

Source: `Maters-Project-V3/chapters/Appendix_Spline_Study.tex`, `chap_12_modeling_framework.tex` §12 "Surrogate
Modeling Strategy"; code `COMPASS/compass/surrogate/`.

| Thesis claim | Evidence | Caveat (BUGS) |
|---|---|---|
| GP lowest/tied-lowest error on all 6 canonical surfaces | Tables canonical_a/b, n = 140, 3 % noise, 8 repeats | B-01 noise floor compresses ranking; B-05; B-09 |
| GP→grid→cubic interpolant keeps GP accuracy, 19–32× faster | canonical_b, eval_speed | B-10 one grid; B-14 one n |
| GP-variance scout saves ~44 % FEA on `collapse_knee` (p<0.05) | Table scout_knee | B-02 control is i.i.d. random; B-03 GP deliverable only; B-08 power |
| Scouting n.s. on real cache | Table scout_realcache | B-08; B-06 noise floor overstated |
| Random beats scouts on `oscillatory` | Table scout_oscillatory | consistent with B-02 (space-filling vs localisation) |
| GBT 11.3 % vs GP 12.7 % CV on real cache; GBT not used (non-smooth) | Table cv_full | B-11 no CI |
| Target/space choice minor; floor-bound exclusion is the big lever | target_selection | B-05 |
| (Thermochemistry) direct uniform sampling beat surrogates when cached evaluations are cheap | §12 text | cost crossover — §M.8 |

**Gaps named by the user:** (G1) no multi-fidelity study for any surrogate; (G2) scouts tested only against a GP
deliverable, no native or cross combinations; (G3) one upscaling technique; (G4) too few canonical surfaces;
(G5) optimizer performance on the surrogate never measured; (G6) no comparison of optimizer types; (G7) assumed
closest surrogate ⇒ best optimum; (G8) no scaling laws vs data amount, acquisition cost, MF quality, noise quantity and
quality, surface type; (G9) coupling between algorithm, surrogate and design space not studied.

## 3. Data assets

| Asset | Contents | Status |
|---|---|---|
| `COMPASS/results/tmf_cache/tmf_bbd96c4b56.csv` | 901 FEA runs (60×12 mesh), 623 non-floor-bound; inputs R, p, T; outputs t_fem, t_scalar, TMF, damage; ~961 CPU-h total, mean 1.07 h/run | **Available** — the dataset the thesis used. Pre-Bauschinger. |
| `tmf_dca5926004.csv` | 203 runs (103 usable) — later physics version | Available |
| `tmf_5f77ee7aa5.csv` | 15 runs on coarse 40×10 mesh | Available — a tiny **mesh-fidelity** level |
| `t_scalar` column | closed-form cruise sizing at every point | **Free low-fidelity model** for MF experiments on real data |
| Analytic suites | VLSE, BBOB/COCO, Jamil–Yang, `mf2`, Mainini MF set | public |
| Math 796 HW1 test suite | 32 two-dimensional VLSE functions in 6 categories (many local minima 9, bowl 5, plate 5, valley 4, steep ridges/drops 3, other 6) + MATLAB optimizer comparison | **Found**, copied to `data/reference/math796_hw1/`; seeds the canonical suite and the optimizer baselines |
| Aircraft performance dataset (Math 796 final report; repo `aircraftPerformancePrediction`) | historical aircraft, 5 outputs (weight fractions, T/W, shaft power), heterogeneous engine types | **In scope (author, 2026-10-03).** Available. Second **real tabular engineering** dataset where trees did well: test R² GBT 0.549, deep ANN 0.313, transformer 0.585, linear −0.853 (with jets). Candidate for RQ8 transfer — different regime (n in the hundreds, d larger, strongly stratified) |

So, contrary to the worry, the real FEA data still exist and no FEM re-runs are needed. The real data serve as the
**engineering anchor** (one realistic, noisy, regime-partitioned 3-D problem with a natural LF model); the canonical
suites carry the factorial science.

## 4. Research questions

- **RQ1 (learners).** How does each surrogate family's accuracy — value, derivative, ranking, calibration — scale with
  budget n, dimension d, noise level/type, and landscape class? Where are the crossovers (e.g. GP→GBT)?
- **RQ2 (sampling).** Does adaptive sampling beat the best *non-adaptive space-filling* design (not just i.i.d. random),
  and does the benefit depend on whether scout and deliverable share a model family (native vs cross)?
- **RQ3 (multi-fidelity).** For each learner family, when does adding a low-fidelity source pay, as a function of
  LF–HF correlation r, relationship type (linear/nonlinear), cost ratio κ and LF budget fraction φ? Do simple
  feature-augmented MF trees/NNs compete with co-kriging/NARGP?
- **RQ4 (upscaling).** Which upscaling route (none; grid→interpolant at various resolutions; smoothing; P-spline/MBA/THB
  directly; sparse grids; distillation) preserves or improves accuracy and derivative quality — and can upscaling
  regularise a rough learner (GBT) into a good optimizer-facing surrogate?
- **RQ5 (optimization).** Given a surrogate, which optimizer class yields the lowest true regret, and how weakly does
  global accuracy predict regret (M.16–M.17)? Is there an algorithm × surrogate × landscape interaction?
- **RQ6 (cost).** At what simulation cost does each level of pipeline sophistication pay for itself?
- **RQ7 (selection).** Can landscape features computed on the initial design predict the best pipeline, out of sample?
- **RQ8 (real data).** Do the canonical findings transfer to the real FEA problem, and what explains GBT's advantage there?

## 5. Hypotheses (pre-registered before running)

- **H1** On smooth, stationary, low-d surfaces at small n, GPs (and PCE/RBF) beat trees in clean-truth error; the gap
  shrinks with noise and closes/reverses with discontinuities, plateaus/floors, regime changes, uninformative inputs
  and larger n.
- **H2** Most of the thesis "GP-variance scout" gain is reproduced by a maximin/Sobol' design with no model (B-02).
  Genuinely y-adaptive acquisition helps only on localised-feature surfaces, and helps most when scout = deliverable family.
- **H3** GBT's real-cache win stems from one or more of: (a) heavy-tailed / heteroscedastic FEA noise, (b) regime
  structure inside the "smooth" region (residual floor/kink effects), (c) the target being nearly piecewise in one input
  (`R` collapse knee), (d) GP hyper-parameter pathologies (nugget at bound — documented in strategies.py:197-203).
  Each is testable by reproducing it on a canonical surface with the matching feature.
  *Diagnostics from the literature (DEPTH_NOTES):* (i) Grinsztajn's target-smoothing test — smooth the FEA target with a
  Gaussian kernel at increasing length-scales; if GBT degrades and GP does not, the data are irregular in a way GP
  cannot represent; (ii) random input rotations (trees are orientation-sensitive, isotropic GP/MLP are not);
  (iii) added uninformative inputs. Run the same three on canonical surfaces with known regularity.
- **H4** MF helps only above a correlation threshold (r ≳ 0.9, Toal) and within an LF budget-fraction window; nonlinear
  MF (NARGP, feature-augmented NN/GBT) widens the window when the relationship is nonlinear. On the real data, the
  `t_scalar` multiplicative bridge (= thesis TMF) is already most of the MF benefit.
- **H5** Upscaling a smooth learner costs ≈ nothing at adequate grid size; upscaling a rough learner with a *smoothing*
  spline improves gradient-optimizer regret relative to the raw learner, but tensor grids become infeasible beyond d≈6.
- **H6** Global RMSE ranks pipelines differently from optimizer regret; Kendall-τ on the near-optimal sublevel set
  predicts regret better than RMSE for comparison-based optimizers; sup-norm + gradient error near x* predicts it for
  gradient-based optimizers.
- **H8 (F10)** A change of basis wins exactly when the surface is simple in that basis, and the gain is predictable
  from the initial design: Fourier/CS wins on oscillatory surfaces (where the thesis GP-variance scout lost to random),
  wavelets on localised knees/cliffs, active-subspace/PPR on rotated-ridge and anisotropic surfaces, tensor-train on
  additive/separable ones, and physics-dictionary latents where such features exist. Learned nonlinear encoders (DKL,
  SINDy-AE) over-fit at n ≲ 20d and only pay at larger n or with LF inputs; the kernel-flow objective reduces that
  over-fitting relative to ML-II. Compression (randomised SVD / TT) speeds up upscaling and scout refits by orders of
  magnitude at negligible error up to a rank threshold, and makes upscaling feasible for d > 6.
- **H9 (E12, added 2026-10-11, before E12 runs)** Rational surrogates beat every other class by orders of magnitude on
  clean data with pole/knee/resonance structure, and lose that edge as noise rises (≥ 1 %), because AAA-type methods
  interpolate and noise creates spurious pole–zero pairs. Pairing AAA with a dimension-reducing structure (ridge
  direction, additive terms) carries the gain past d ≈ 3 only when the structure is present. A GP with a rational
  mean keeps most of the gain and stays robust to noise, because the GP absorbs what the rational trend misses.
- **H7** There is a cost crossover: below some c_H (relative to fit cost), uniform/space-filling sampling with a simple
  learner wins (as for the thesis thermochemistry ROM).

## 6. Frameworks (pipelines) and stages

A **framework** is a dataflow; a **pipeline** is a framework with one algorithm chosen per stage.

| ID | Framework | Stages |
|---|---|---|
| F0 | **Thesis two-stage**: space-filling init → scout loop → intermediate model → dense grid → spline deliverable → optimizer | S1 S2 S3 S4 S5 S6 |
| F1 | One-shot: DoE → learner → optimizer | S1 S4 S6 |
| F2 | Adaptive direct-smooth: adaptive sampling → smooth learner used directly (GP mean, P-spline, RBF, NN) → optimizer | S1 S2 S3 S4 S6 |
| F3 | Optimization-directed (EGO/BO, SMAC, TPE, TuRBO, DYCORS): infill aims at the optimum, not global accuracy | S1 S2(opt) S3 S6 |
| F4 | Trust-region model management (provably convergent; corrections enforce first-order consistency) | S1 S4 S6 |
| F5 | Multi-fidelity: LF sampled densely → HF correction (bridge, co-kriging, recursive, hierarchical, NARGP, MF-NN, feature-augmented trees, space mapping) → any downstream | S0 + any |
| F6 | Partitioned: classifier (feasible / floor-bound / infeasible) + per-regime learners (TGP, MoE, gp_regime) | S4' |
| F7 | Ensemble: multiple learners combined by CV weights or stacking | S4'' |
| F8 | Physics-structured: physics dictionary / physics mean / monotone constraints | S4 |
| F9 | Meta-learned prior: TabPFN / neural process as learner and scout | S3 S4 |
| F10 | **Change-of-basis / latent** (from the author's DMD / CS-DMD / SINDy-autoencoder ROM work): transform x and/or represent f in a basis where it is sparse, low-rank or low-dimensional; fit there; optionally co-learn transform + fit; optionally compress intermediate stages for speed (M §3.10) | S4 (+ S2 when the method picks its own samples, e.g. TT-cross; + S5 compressed upscaling) |

**Stage menus** (the "swap in a bunch of algorithms" ablation):

- **S0 fidelity allocation:** HF only · fixed LF fraction φ · cost-aware MF acquisition.
- **S1 initial design:** i.i.d. random · LHS · maximin-LHS · Sobol' · Halton · CVT · tensor grid.
- **S2 acquisition:** none · max-variance · IMSE/ALC · EIGF · MEPE · LOLA-Voronoi · TEAD · QBC · CV-error · sequential
  maximin (model-free) · EI/LCB (optimization-directed) · U-function (boundary-directed) · cost-weighted variants.
- **S3 scout / uncertainty model:** GP (frozen θ / refit θ) · RF-IJ · QRF · bootstrap GBT (K=4/10/20) · NGBoost · deep
  ensemble · MC dropout · BART · TabPFN · conformal wrappers.
- **S4 learner (deliverable or intermediate):** linear/poly · sparse PCE · sparse physics · RBF (TPS, MQ, Gaussian) · GP
  (Matérn 3/2, 5/2, RBF; ARD; nugget policy) · heteroscedastic GP · TGP · MARS · SVR · KRR · RF · GBT (XGB/LightGBM/
  CatBoost, ± monotone) · BART · MLP · deep ensemble · KAN · TabPFN · P-spline/GAM · IDW · natural neighbour · MLS ·
  GMDH · AAA-rational · ensembles.
  **F10 additions:** PPR · active-subspace GP / polynomial ridge · input-warped GP · deep kernel learning (ML-II vs
  kernel-flow objective) · static SINDy-autoencoder (encoder + sparse dictionary) · compressed-sensing fits in Fourier /
  Chebyshev / Legendre / wavelet bases · functional SVD (2-D) / tensor-train (TT-cross) · combinations (AS rotation → TT;
  log/warp → CS) · AutoML co-search over {transform × basis × learner}.
- **S5 upscaling:** none · grid m ∈ {6, 12, 24, 48}/axis × {linear, cubic tensor, not-a-knot B-spline, smoothing
  spline} · MBA · THB · P-spline on scattered data · Smolyak sparse grid · Chebyshev · NN/KAN distillation ·
  **compressed upscaling** (randomised HOSVD / TT-SVD of the baked grid, or TT-cross of the intermediate model directly).
- **S3/S2 speed variants:** Nyström / random-feature GP scouts (compressed refits inside the AL loop).
- **S6 optimizer:** IPOPT/SLSQP multistart · L-BFGS-B · trust-constr · Nelder–Mead · COBYLA · DIRECT · DE · CMA-ES ·
  PSO · basin hopping · (F3/F4: optimizer may query f).

The full cross product is far too large; see the design in §7.

## 7. Experimental design

### 7.1 Factors
| Factor | Levels |
|---|---|
| Problem | ~40 analytic functions spanning ELA classes (smooth/separable, ill-conditioned valley, multimodal regular, multimodal irregular, plateau/floor, kink, discontinuity, localised knee, oscillatory, additive vs interacting, uninformative inputs) from VLSE/BBOB/Jamil–Yang + the 6 thesis surfaces + engineering functions (Borehole, OTL, Piston, Wing weight) + real FEA |
| Dimension d | 2, 3, 5, 8, 10 (20 for scalable learners) |
| Budget n (HF-equivalent) | 5d, 10d, 20d, 50d, 100d, 300d |
| Noise level | 0, 0.5 %, 1 %, 3 %, 10 % of sd(f) |
| Noise type | additive, multiplicative, heteroscedastic, heavy-tailed, deterministic-numerical |
| MF: correlation r | 0.5, 0.8, 0.9, 0.95, 0.99; linear vs nonlinear relationship |
| MF: cost ratio κ | 3, 10, 30, 100, 1000 |
| MF: LF fraction φ | 0, 0.1, 0.25, 0.5, 0.8 |
| HF unit cost c_H (for wall-clock regret) | 1 ms, 0.1 s, 10 s, 1 h |
| Seeds | ≥ 30 (common random numbers) |

### 7.2 Phased design (to keep it tractable)
1. **Screen (Phase 1):** each stage's menu varied one-at-a-time around a reference pipeline, on a 12-problem screening
   subset, 3 budgets, 2 noise levels → keep the top ~5 per stage plus every thesis method and every "surprise".
2. **Learner study (RQ1, RQ8):** survivors × all problems × d × n × noise, clean-truth scoring, derivative and ranking
   metrics. Fixes B-01, B-05, B-09.
3. **Sampling study (RQ2):** scout × deliverable full factorial (native + cross), with space-filling controls. Fixes B-02,
   B-03, B-12, B-16.
4. **MF study (RQ3):** MF methods × learner families × (r, relationship, κ, φ), plus real-data `t_scalar`/coarse mesh.
5. **Upscaling study (RQ4):** S5 menu × smooth and rough learners, with derivative metrics. Fixes B-10.
6. **Optimization study (RQ5, RQ6):** surrogate × optimizer × problem; regret, success rate, cost. Fixes B-04.
7. **Selection model (RQ7):** ELA features → best pipeline; leave-problem-out validation.
8. **Real-data transfer (RQ8):** repeat key comparisons on the FEA cache with 30-seed repeated CV and retrospective active
   learning; test H3's explanations.

### 7.3 Scoring
Primary: clean-truth NRMSE (M.3), true regret (M.1) at matched cost (M.18). Secondary: derivative error (M.4), Kendall τ
on sublevel sets, calibration (NLPD, coverage), fit/predict time. Statistics per M §9.

### 7.4 Compute estimate (to refine after Phase 1)
Analytic evaluations are ~free; cost is model fitting. Rough: 40 problems × 5 d × 6 n × 5 noise × 30 seeds ≈ 180 k
datasets per learner; at ~0.5 s average fit (GP at n≤3000 dominates) and ~25 learners ≈ 625 CPU-h for Phase 2 alone →
feasible on the "more powerful computer" or a cluster; prune n×d corners where GP is O(n³)-infeasible.

## 8. Paper outline (part review, part study)

1. **Introduction** — expensive analyses in design; the accuracy-vs-decision gap; GP-vs-trees tension across fields;
   contributions.
2. **A cross-disciplinary map of surrogate modelling** (review; SOURCES §1–2)
   2.1 Lineages: geostatistics → DACE/kriging; approximation theory → splines/RBF/sparse grids/rational; statistics →
   regression/MARS/GAM/BART; ML → trees/NN/foundation models; physics → PCE/ROM/space mapping. 2.2 Forgotten and
   under-used methods (GMDH, Shepard/Sibson/MLS, Lipschitz optimal recovery, AAA rational, MBA/THB, Smolyak).
   2.3 What each field optimises for and why their rankings disagree.
3. **Uncertainty, sampling and active learning** (SOURCES §3–4).
4. **Multi-fidelity modelling** (SOURCES §5; M §5) — including the "un-named MF" in many engineering ROMs (bridge targets).
4b. **Changing the domain: latent, sparse-basis and low-rank surrogates** (SOURCES §2.7; M §3.10) — the ROM view
   (POD/DMD/SINDy) carried over from dynamics to static response surfaces; co-learning; compression for speed.
5. **From learner to optimizer-ready surrogate: upscaling** (SOURCES §6; M §6).
6. **Surrogate-based optimization and the accuracy fallacy** (SOURCES §7; M §7).
7. **Theory** — approximation rates, noise floors, no-free-lunch, regret bounds; what theory predicts per landscape class.
8. **Study design** (§7 here).
9. **Results** — RQ1–RQ8.
10. **Practical guidance** — decision chart keyed to measurable features, budget and cost.
11. **Limitations, threats to validity.**
12. **Conclusions.** Appendices: full tables, reproducibility (code + data DOI), thesis errata (BUGS S1/S2 items).

## 9. Results log

Entries: `YYYY-MM-DD · experiment ID · finding · file`.

- 2026-10-03 · **E1** · Reproduction gate passed: 71/72 published App. G canonical cells reproduced within CIs with
  the thesis' own COMPASS code (miss: `gp_physics_mean` on `clamp_floor`, 3.8 vs 4.4 — likely a later edit of the
  sparse-physics dictionary). · `results/E1_canon_report.md`
- 2026-10-03 · **E1** · Clean-truth scoring (30 seeds): true relative errors are 2–4× below the published noisy-CV
  numbers (GP ≈ 0.8–2.4 % vs 3.0–3.8 %); per-surface rankings almost unchanged (Spearman 0.91–0.99). The 3 % noise
  floor *compressed* the gaps — GP's lead over GBT on `smooth` is 2.4× on clean truth vs 1.2× as published. The
  thesis conclusion (GP best on the canonical surfaces) stands and is stronger; the published magnitudes are not.
- 2026-10-04 · **E2a** · Learner screening, 32 300 fits (45 configs × 12 problems × 3 n × 2 noise × 10 seeds;
  Kaggle + laptop). GP family leads overall (mean rank: SMT kriging 7.4, hetGP 7.8, SMT-KPLS 9.0, GP 9.4); designed
  strengths confirmed (trees win `axis_step` and `tree_draw`; CS-Fourier wins `fourier_sparse`; AS-GP wins
  `rotated_ridge` and `smooth_trig`). **Expectations contradicted:** MARS does not win `kink_floor` (AS-GP, GP,
  local GP do); KRR/SVR beat ML-II GPs on the GP prior draw (check the draw's construction and GP fitting, BUGS
  N-14). Training optimizer at scale: L-BFGS best for MLP ensembles (mean rank 17.0 vs AdamW 18.7, Adam 19.0, BB
  23.7, SGD 25.3) and KAN. Shortlist for E3: 35 configs (top 6 ∪ top 2 per problem ∪ thesis counterparts ∪ best
  per method family). · `results/E2a_learners_report.md`, `results/E2a_shortlist.json`
- 2026-10-03 · **E1** · `gp_regime` is identical to `gp` on every canonical surface (no regimes to switch on);
  grid/B-spline variants of GP match raw GP within CI (thesis claim confirmed on clean truth). · same file
- 2026-10-10 · **E3 (interim: all non-SMT learners complete, 783 560 fits; SMT kriging still running)** ·
  2 041 complete cells (problem × n × noise × level, 10 seeds). Best-of-family head-to-head: the GP family wins
  51-78 % of cells at every samples-per-dimension m = n/d. Tree ensembles are strongest at m = 5 (43 %) and fade
  with data (10 % at m = 300). Networks rise with data (3-6 % at m ≤ 20, 34 % at m = 300). Trees win
  discontinuities (74 %) and steep ridges/drops (73 %). GP leads on smooth (97 %), ridge (96 %), multiscale (93 %),
  engineering (89 %) and the thesis problems (81 %). Thesis pair GP vs XGBoost: geometric-mean NRMSE ratio
  xgb/gp 1.7 at m = 5 rising to 3.1 at m = 300, but noise closes the gap (5.7× noise-free, 1.5× at 10 % additive).
  `prior_draw` is near even (GP 52 %, trees 47 %), which is unexpected for GP prior draws (BUGS N-14 still open).
  Gradients: GP family best (grad NRMSE ≈ 0.5); boosted trees 1.2-5.8. The wave-1 preview (L-BFGS MLP ensembles
  leading among the slow learners at n = 600-1000) does not hold over all n: overall mean rank 17. · `results/E3_learners_report.md`
- 2026-10-11 · **E3 inference (non-SMT, E2a-selected champions)** · Champions picked on E2a: hetgp, catboost,
  mlp_ens[lbfgs], rbf_tps, ppr, ens_press. On 82 problems, Wilcoxon signed-rank with Holm: the GP champion beats
  every other champion. Geometric-mean NRMSE ratio vs catboost 0.45 (cluster-bootstrap CI 0.36–0.57,
  p_Holm = 5e-9), vs networks 0.58 (0.50–0.67), vs rbf_tps 0.49. The Bayesian signed-rank test (ROPE ±10 %) puts
  P(GP better) = 1 for all five pairs. Trees vs RBF and trees vs basis are undecided (p_Holm 0.43 / 0.99). The
  per-problem effects are wide, so P(equivalent) = 0 everywhere: the family matters a lot per problem even where
  the average is even. Performance profiles: GP champion within 1.5× of the best in 83 % of cells and within 2× in
  92 % (trees 45 % / 55 %). Networks are worst at m = 5–10 and second at m = 100–300. GP fits used E3's 1 restart
  (N-14), so these margins are conservative. · `results/E3_stats_report.md`,
  `results/figures/E3_performance_profiles.png`

- 2026-10-25 · **E3 + E3x complete (D-9; 169 problems, 4 647 complete cells at n ≤ 1000, 38 methods)** · No
  universal winner: 37 of 38 methods are best in some cell. Held-out selection (picked on seeds 0-4, scored on 5-9),
  geometric mean × per-cell oracle / within 2× / worst decile: single best (pce_lars) 2.79 / 65 % / 12.1×; best per
  nominal category (26) 1.65 / 86 % / 2.8×; best per data-driven type (26) 1.42 / 91 % / 1.9×; best per problem
  1.19 / 95 % / 1.5×. Three coarse data-driven types (ARI vs categories 0.08): rugged/discontinuous/multimodal (71
  problems, boosted trees: catboost 1.25×), polynomial-like (24, pce_lars 1.67×, rsm2 2.09×), smooth/kinked/ridge (74,
  smt_kpls 1.91×, hetgp/gp 1.97×); every type spans d = 2-10. Method groups (11, ARI vs families 0.47) cut across
  families: ok_variogram with idw/knn/lipschitz, smt_kpls with the RBF/MLS interpolators, pce_lars with krr/svr.
  At n ≤ 500 with smt_krg (3 956 cells): wins pce_lars 705, smt_krg 512, as_gp 293, rsm2 276, catboost 224; smt_krg
  has the best worst decile (4.5× vs pce_lars 11.1×). The top of the table depends on the suite (E3 core: GP/kriging;
  E3x classic functions: PCE/RSM), but see the next entry: the overall ordering is stable (ρ = 0.89).
  The selection numbers here are in-sample over problems; the LOPO versions are in the next entry.
  · `results/E3_taxonomy.md`
- 2026-10-25 · **E3 + E3x selection inference** (`code/analysis/e3_selection_stats.py`; unit = problem, 169;
  leave-one-problem-out picks on seeds 0-4, scored on seeds 5-9). (1) Kendall's W of method rankings across
  problems 0.37 (CI 0.34–0.42): rankings agree only weakly. Within data-driven types: polynomial-like 0.82,
  smooth/kinked 0.64, rugged 0.39 (no more concordant than overall). (2) Geometric mean × oracle (cell-weighted) /
  worst problem decile: single best 2.79 / 15.5×; nominal category 2.07 / 9.6×; 3 data-driven types 2.36 / 33×;
  26 data-driven types 1.61 / 3.0×; per problem 1.19 / 1.5×. With Holm, every policy beats the single best
  (p ≤ 4e-6). 26 types beat nominal categories (×1.41, CI 1.11–1.88, p_Holm 0.004). 3 types do not beat nominal
  categories (p 0.40), and their misassigned problems are costly. (3) Permutation test, 3 types vs 500 equal-size
  random partitions: gain ×1.06 vs 95th percentile ×1.03, p = 0.012: the structure is real but coarse types give
  little. (4) E3 vs E3x rankings: Spearman 0.89 (0.81–0.95), so the ordering is stable but the winner moves.
  pce_lars goes 10th → 1st (p_Holm 6e-4); hetgp and gp do worse on E3x (p_Holm 0.005, 0.025). At n ≤ 500, smt_krg
  is 1st on E3 and 2nd on E3x. E2a-champion tests on all problems: the GP champion (now smt_krg) beats every other
  champion (ratio 0.37–0.61, p_Holm ≤ 2e-19). · `results/E3_selection_stats.md`, `results/E3_stats_report.md`
- 2026-10-26 · **E12 complete (H9; 80 640 tasks, 69 049 ok fits, 252 cells)** · Non-ok: 11 520 by design
  (univariate AAA on d > 1) + 71 timeouts/crashes (0.1 %). Best rational config vs best reference learner per cell
  (share won / geometric-mean ratio): rational-structure problems at noise 0, 0.1 %, 1 %, 10 %: 88 % / ≈0
  (machine precision), 81 % / 0.16, 83 % / 0.43, 67 % / 0.85; controls without rational structure: 52 % / 0.05
  (clean only), then 38 % / 1.21, 19 % / 1.28, 5 % / 1.25. So rational surrogates win where the structure exists
  and keep part of the margin up to 10 % noise; on other functions they help only on clean data. Workhorse:
  least-squares rational `rat_ls` (most wins, 53 cells); Tikhonov-regularised `rat_ls[reg=tik]` is the most
  noise-robust on rational problems (3.2–3.4× the per-cell best at 0.1–1 % noise vs gp 10.8 / 4.0). Univariate
  AAA collapses with noise (18× → 164× the best), but the robust profiles recover most of it (continuum AAA 1.5×,
  Floater–Hormann 3.2× at 10 %). The novel pairings track their parents: additive-AAA ≈ GAM, GP with an AAA mean
  ≈ GP (2.5× vs 2.1× at 10 %), ridge-AAA worse. H9 supported for the established methods, not for the pairings.
  · `results/E12_report.md`
### Deviations from the pre-registered design (STUDY_PLAN principle 5)
- **D-1 · 2026-10-09 · E3 · `smt_krg` capped at n ≤ 500** (the other O(n³) learners keep n ≤ 1000, CAP1000). On
  Kaggle every `smt_krg` fit at n = 1000 hit the 900 s per-task cap (131/131, SMT track wave 1), so the 2 700
  n > 500 tasks would have cost ≈ 675 CPU-h and recorded only timeouts. `smt_kpls` (same model family, PLS-reduced
  hyper-parameters) keeps n ≤ 1000 (≈ 210 s per fit at n = 1000). The 131 timeout records stay in the data and are
  reported as "exceeds 900 s at n = 1000". Effect on conclusions: the large-n comparison of the GP family rests on
  `gp`, `gp_se`, `hetgp` and `smt_kpls`. Approved by the author. · `code/surr/runner.py` (CAP500)
- **D-2 · 2026-10-11 · E3 · six E2a-cut methods reinstated:** `idw`, `knn`, `qrf`, `ngboost`, `mc_dropout`,
  `poly_ridge` (E2a configs unchanged; 146 780 tasks, ≈ 80 CPU-h). The study is a review and survey of method
  classes, not only a horse race, and these were cut at E2a because their family was already represented, not on
  accuracy. QRF and NGBoost each won 7–8 E2a cells. `mc_dropout` gradients fixed first (BUGS N-19); its earlier
  E2a gradient metric is invalid. Approved by the author.
- **D-3 · 2026-10-11 · E3 analysis · method-level results lead.** Family claims use champions selected on E2a
  (independent data). Per-category "best method" picks are selected on seeds 0–4 and reported on held-out seeds
  5–9. Pairwise tests: Wilcoxon signed-rank with Holm (as in the thesis); effect sizes are geometric-mean ratios
  with a cluster bootstrap over problems; Bayesian signed-rank with ±10 % ROPE; Dolan–Moré performance profiles.
- **D-4 · 2026-10-11 · survey extension and symmetric tuning arm.** Twelve method classes added
  (`learners/survey.py`): GAM, tensor P-spline, symbolic regression (gplearn), sparse GP (SGPR), warped GP, 2-layer
  deep GP, last-layer-Laplace BNN, mean-field VI BNN (textbook ELBO and tempered KL weights 0.1 / 0.01, because the
  untempered ELBO underfits at these n), BART (stochtree), Gaussian-gated mixture of experts, natural-neighbour
  (Sibson) interpolation, and AAA rational (1-D, studied in E6). They are screened in E2b on the exact E2a grid
  (9 360 fits, laptop), then go to E3. E3s_tuning gives the leading trees a 30-trial random search and the MLP
  ensemble 10 members on seeds 0–4, the counterpart of E3s_gp_restarts, so no family is compared at a budget only
  it received. TabPFN stays blocked by its licence (BUGS N-03). Approved by the author.
- **D-5 · 2026-10-11 · new study E12 (rational surrogates, H9).** Established: `paaa` (scattered-data p-AAA),
  `rat_ls` (LS rational + Sanathanan–Koerner). New pairings, with no prior use found (novelty note:
  `data/literature/notes/aaa_multivariate.md`): `ridge_aaa`, `additive_aaa` (spline/rational hybrid), `gp_ratmean`.
  Univariate `aaa_rational` on new 1-D problems. New block P-RAT (10 problems; outside core_set, so E3 is
  unchanged). 35 280 fits, local after E2b. Run walls are set by cost, not by expected failure: cheap runs where a
  method should fail are kept as evidence (author's rule).
- **D-6 · 2026-10-11 · E12 robust-rational variants (before E12 runs).** Five 1-D profile methods shared by all
  pairings: hold-out AAA with pole/spike rejection; residue-based Froissart cleanup (detect and remove, LS refit;
  Nakatsukasa et al. 2018); SVD numerical-rank stopping (robust-Padé idea, Gonnet et al. 2013); continuum AAA on a
  1-D GP mean (Driscoll et al. 2024); Floater–Hormann (provably pole-free). `rat_ls` gains a Tikhonov denominator
  (q = 1 + Σ b_k φ_k, degree-weighted penalty, λ on hold-out) and a positive-Bernstein denominator (provably
  pole-free on the box). E12 = 32 configs, 80 640 fits. Approved by the author.
- **D-7 · 2026-10-11 · planned methods implemented for fixed designs** (`learners/latent.py`): Kernel-Flows GP,
  low-rank CP (the scattered-data functional SVD), functional tensor train by ALS, static SINDy autoencoder. ALS needs
  an explicit intercept and a warm-started final refit (non-convex). Smoke test: CP beats the GP 8× (d = 5) and 28×
  (d = 10) on low-rank products; Kernel Flows recover nonstationary_d2 where ML-II fails (0.065 vs 1.0). Added to E2b
  (now 14 400 fits). E2a/E2b screening is a fairness and smoke check only: its 12 problems favour GP and tree
  families and have no polynomial, additive, low-rank or network-native case. No method is cut on E2a/E2b; every
  method goes to E3's 82-problem core set. Still planned, needing their own designs or data: Smolyak, TT-cross
  (sampling/upscaling studies), Sobolev MLP (gradient data; with gradient-enhanced kriging).
- **D-8 · 2026-10-13 · headline analysis = selection, with data-driven groupings (author's direction).** The paper's
  claim is that no surrogate wins everywhere but the winner is predictable: a guide to which method when and the
  precursor to a feature-based selector (E10), uniting methods from different fields. Primary E3 results are now:
  (1) the selection gap: single best method vs best per problem type vs best per problem vs the per-cell oracle,
  with picks learned on seeds 0–4 and scored on seeds 5–9; (2) method groups and problem types learned from the
  results (`code/analysis/e3_taxonomy.py`), not the a-priori families and categories. The E2a-champion family
  comparison is demoted to a secondary result, and E2a/E2b are used only as screening, never for inference.
  First numbers (n ≤ 1000, 2 229 cells): 38 of 39 methods win somewhere. Single best is 2.56× the oracle (geometric
  mean), best per type 1.49×, best per problem 1.18×. Data-driven method groups agree only partly with the nominal
  families (adjusted Rand 0.39): KAN, NGBoost and QRF behave like trees; SMT-KPLS and ordinary kriging behave like
  the RBF/kernel interpolators, not the GP core; MARS pairs with PCE. Data-driven problem types barely follow the
  nominal categories (adjusted Rand 0.08), yet at equal granularity (24) they select as well (1.49×) with
  lighter tails (worst decile 1.9× vs 2.4×). E10's selector should therefore target the data-driven types or the
  winners directly, from features measured on early samples.
- **D-9 · 2026-10-13 · E3x: every problem E3's core set left out, at the full E3 design (author: "add them all
  back in").** 89 problems: the 11 designed P-FEAT probes at d = 10 (nonstationary, regime, tree/nn draws, pole-knee,
  plateau-bump, oblique-step, multiscale, low-rank product, monotone, quadratic), the 68 remaining VLSE benchmark
  functions (20 2-D plus the scalable families at d = 3/5/8/10) and the 10 P-RAT problems. Same learners as E3;
  1 057 520 fits (~2 000 CPU-h, ~5 days on Kaggle). A separate experiment, so E3's finished tasks and the sensitivity
  runs derived from them are unchanged. The analysis reads E3 and E3x together. Queue: GP restarts → E3x → tuning.
- **D-10 · 2026-10-25 · later studies coded; Kaggle stays serial (author's call).** E9 (`E9_optim`, 24 700 tasks):
  16 surrogates spanning the E3 behaviour groups + the true function × 17 optimizers (9 gradient methods twice:
  finite differences inside the budget, and the surrogate's own gradient) × 38 problems spanning the three
  data-driven types × shifted instances 0-9 (the plan said 30; 10 for cost, ~400 CPU-h) × n ∈ {10d, 50d} × noise
  {0, 1 %}. One budget of 500·d surrogate evaluations, with the incumbent scored on the true function at 10d … 500d
  (anytime regret; a run that overshoots its budget is scored at the budget). 13 of the 380 instances have an
  unconfirmed f* (michal_d5, griewank_d5, borehole, tree_draw_d5, pole_knee_d5 seeds); flagged per record. E4:
  `E4_mechanisms` (30 400 fits; Grinsztajn smoothing / rotation / uninformative inputs + GP bound checks) and
  `E4_rair` (7 380 fits; biased / inverse-frequency weighted bootstrap / engine-balanced, paired splits) run on the
  laptop (R-AIR is real data and never leaves it). E10 prototype: `code/analysis/e10_selector.py`. Kaggle order:
  E12 → E9 → tuning, one track at a time. Laptop order (`code/cluster/local_queue.py`): R-AIR → E10 features → E4.
- **D-11 · 2026-10-25 · E13, E6, E8, E5 coded and queued (Kaggle, after the tuning check, serially).**
  E13 (`E13_gradient`, 23 760 tasks): new learners `gek`, `hermite_rbf`, `ge_pce`, `sobolev_mlp`
  (`code/surr/learners/gradient.py`; analytic gradients and derivative covariances checked against finite
  differences in `code/tests/test_gradient_learners.py`) vs the same methods without derivatives + gp + pce_lars at
  cost_mult ∈ {1, 2, d + 1}; 24 problems, 5 seeds (plan: 10; cost). Gradient noise is independent of value noise at
  the same relative level. E6 (`E6_mf`, 14 580): 8 MF methods + HF-only at matched cost on all 27 P-MF pairs, nested
  Sobol' designs; the plan's r × κ × φ grid is represented by the constructed linear (r 0.95) / weak (0.5) /
  nonlinear / shifted pairs rather than a continuous sweep. E8 (`E8_upscale`, 7 560 tasks; one intermediate fit +
  5 upscalers + 6 optimizers each) on d = 2 and 5 (tensor grids are infeasible above; recorded). E5 (`E5_sampling`,
  5 720): 13 scouts × 22 problems × noise {0, 1 %} × 10 seeds (plan: 30), batch of d points per scout refit
  (kriging-believer fill), deliverables fitted at 10d / 20d / 50d. Estimated ~300 CPU-h in total (~1.5 waves).
  Analyses ready: `code/analysis/e9_analysis.py`, `e12_analysis.py`.
- **D-12 · 2026-10-26 · E11 on R-FEA coded (`E11_fea`, 11 070 local fits).** The thesis cache's 623 physical runs
  (converged, not floor-bound; read in place from COMPASS, read-only). Every E3 learner config × use of the free
  scalar model {direct: log t_fem; tmf: log TMF, rebuilt as TMF·t_scalar (the thesis bridge); aug: t_scalar as a
  4th input} × n_train {60, 140, all ≈ 498} × 30 paired 80/20 splits; metric = relative RMSE of t_fem (thesis
  metric). Replaces the plan's nested CV (the learners tune internally). Not yet coded for E11: retrospective active
  learning on the cache and the optimizer proxy (rank of the chosen design among held-out runs). Laptop order: R-AIR
  → E11 → E10 features → E4 mechanisms. The local queue now has a 70-min watchdog: a runner stalled at start under
  memory pressure for 21 h on 2026-10-25 (it checks --max-hours only when a task finishes).
  Added the same day: the optimizer proxy for real data (Kendall τ on held-out runs, true percentile of the run the
  surrogate would pick, top-10 % overlap) in every E11 record, and `E11_al` (180 local tasks): retrospective active
  learning with the cache's training part as the pool, 9 scouts × 20 splits, 5 deliverables at 30 / 60 / 140 runs.
- **D-13 · 2026-10-26 · E14 added: self-designing surrogates (the coverage matrix's last planned methods).**
  Smolyak (combination technique, nested Clenshaw–Curtis, barycentric interpolation) and TT-cross (alternating
  maxvol cross on a Chebyshev grid, rank and grid sized to the budget) in `code/surr/selfdesign.py`, tested in
  `code/tests/test_selfdesign.py` (Smolyak exact on low-degree polynomials and convergent; TT-cross recovers a rank-3
  function to 1e-15). They choose their own points, so `E14_selfdesign` (4 704 tasks) compares them with gp,
  pce_lars, catboost and rbf_tps on a Sobol' design of the same budget {50, 200, 1000}. Smolyak uses only the
  largest level that fits (200 → 61 points at d = 5); records keep the points used. Kaggle, after E5.
- **D-14 · 2026-10-26 · the coverage matrix's remaining planned methods.** (a) Upscalers `smolyak_grid` and
  `tt_grid` (the self-designing interpolants applied to the intermediate model, ≤ 20 000 model evaluations): the
  first upscalers feasible above d = 5, so E8 gains 4 problems at d = 10 (n = 20d, 5 instances: one d = 10 task
  took 45 min on the laptop; 7 840 tasks in all, 2 h per-task cap). (b) E9b
  (`E9b_managed`, 4 560 tasks, `code/surr/managed.py`, tests `code/tests/test_managed.py`): EGO, TuRBO-1, DYCORS and
  trust-region model management query the TRUE function, budget 50·d, plus random and Sobol' baselines, on the E9
  problems × 10 instances × noise {0, 1 %}; the incumbent is the best OBSERVED point. GP hyper-parameters are
  re-optimised every 10 evaluations (cost control; the acquisition rules are unchanged). The E9 report's new section
  7 compares managed loops, fit-once-then-optimize and optimizers on f at matched true-evaluation cost (H7).
  (c) `mf_nn` (Meng & Karniadakis 2020) joins E6 (now 16 200 tasks); its L2 weight on the nonlinear map is chosen by
  5-fold CV on the HF points (a fixed 1e-2 forced a linear map and underfit the training data, 29 % NRMSE).
  Still planned, not coded: upscalers MBA and THB (multilevel / truncated hierarchical B-splines).
  Kaggle order: E9 → tuning → E13 → E6 → E8 → E5 → E14 → E9b.
- **D-15 · 2026-10-31 · E8 extended before it runs (author's suggestions).** (a) IPOPT with the surrogate gradient
  joins E8's optimizers, so E8 reproduces the thesis pipeline end to end (intermediate model → upscaled surrogate →
  IPOPT). (b) Two stochastic upscalers (`code/surr/upscalers.py`; tests `code/tests/test_stochastic_upscalers.py`):
  `pou_quadratics`, a partition of unity of K local quadratics fitted to the intermediate's predictions (smooth,
  exact gradients; a stochastic gradient draws one local quadratic by its weight at x), and `subsample_ensemble`,
  the mean of 8 cubic-RBF members each fitted to a random half of the training data (a stochastic gradient uses one
  member: unbiased for the mean gradient, its noise = model uncertainty — the plan's E9 arm (b)). (c) A stochastic
  arm: Adam, SGD-momentum and Robbins–Monro run with the stochastic gradient ("stoch") next to the same methods
  with the exact surrogate gradient ("model"), so the effect of gradient noise on finding the global optimum is
  measured directly. `optimizers.run` gained a `stochastic_grad` pass-through (default path unchanged; tests
  re-run).
- **D-16 · 2026-10-31 · E15 added: the surrogate–optimizer interface (closes a class of gaps, author's
  direction).** The literature review found the ensemble/stochastic gap to be one case of a wider blind spot:
  surrogates are compared by accuracy, rarely by how the optimizer consumes the trained model. E15
  (`E15_coupling`, 8 360 tasks; `code/surr/coupling.py`, tests `code/tests/test_coupling.py`) fits one surrogate
  and applies every coupling strategy at 500·d surrogate evaluations: presentation (mean + L-BFGS-B / CMA-ES,
  Thompson sampling over members, member-sampled SGD, Gaussian-smoothing Adam, Langevin control, consensus-based
  optimization), exact structure-exploiting optimization (MILP over RF / XGBoost / LightGBM, HiGHS; exact against a
  dense grid in the tests), and exploitation/validity (distance-guarded objective, pessimistic μ + σ), each scored by
  true regret and the optimizer's curse (surrogate − true value at the pick). New intermediate models:
  `ens_optw` (CV-optimised weights, Acar & Rais-Rohani 2009) and `mlp_rpf` (randomised prior functions, Osband et
  al. 2018) in `code/surr/learners/ensembles.py`. E9b gains bootstrapped-kriging EGO (Kleijnen et al. 2012) at
  d ≤ 5, instances 0-4 (B = 10 GP refits per evaluation). Not covered (no solver here, recorded as planned): MILP
  for ReLU networks and deterministic global optimization of GPs (MAiNGO). Kaggle: after E9b. *Superseded by D-17.*
- **D-17 · 2026-11-01 · E15 exact optimization extended to ReLU networks and GPs (author's question "can we write
  them?").** Both now run with open-source tools only. (a) `mlp_relu`: a ReLU deep ensemble (d→32→32→1, K = 5,
  bootstrap as `mlp_ens`; narrower than `mlp_ens` so the program stays solvable; the activation and width differ
  and are reported). `coupling.milp_relu` writes the big-M encoding of Fischetti & Jo (2018), with interval-arithmetic
  pre-activation bounds and stable units fixed or linear, and solves it with HiGHS (120 s limit). The tests check that
  the program's objective equals the network's prediction at the recovered point, and that the point is no worse
  than a 401² grid. (b) `coupling.gp_bnb`: spatial branch-and-bound on the GP mean (Matérn-3/2, Matérn-5/2, SE; the
  sklearn `gp`/`gp_se` learners). Each box takes the larger of two lower bounds:
  - an interval bound on each kernel term (Franey, Ranjan & Chipman 2011);
  - a centred RKHS bound, μ(c) − Σ|∂_jμ(c)| h_j − ‖μ‖_H √N(ρ), with N(r) = c[2 − 2κ(r) + 2rκ′(r) − κ″(0)r²].

  The interval bound alone failed to certify Branin at n = 40 (gap 75 after 2·10⁵ nodes); with the centred bound it
  certified in 354 nodes. The tests check that N is increasing, the analytic gradient, and the centred bound against
  sampled minima on 300 random boxes. Limits are 120 s and 2·10⁵ nodes, and the remaining certified gap is recorded.
  Timings (laptop):

  | Cell | GP branch-and-bound | ReLU MILP |
  |---|---|---|
  | levy_d5, n = 50 | certified, 28 s | gap 9·10⁻⁵, 55 s |
  | levy_d5, n = 250 | gap 1.35 at the node cap | gap 0.22 at the time limit |
  | smooth_trig_d10, n = 100 | certified, 30 s | 6.5 s |
  | ackley_d10, n = 500 | gap 21 at the node cap | no incumbent in 120 s, recorded as `no_point` |

  Exact strategies now always record solver status, even when they return no point. Before this change a stale
  status from an earlier call could carry over. E15 is now 12 surrogates, 9 120 tasks. `e15_analysis.py` §4 reports
  the certified share and compares certified with uncertified optima. The paper's §6b no longer lists these methods
  as omissions. Still not reimplemented: Anderson et al. (2020) ideal formulations, and McCormick bounds on the GP
  variance and acquisition functions (Schweidtmann et al. 2021).

### Smoke-test signals (1 seed, small n — direction only, not results)
- 2026-10-11 · **Rational surrogates (E12 smoke, seed 0).** Clean data: `rat_ls`/`paaa` reach 1e-15 on pole/knee
  and ratio problems (GP 1e-2..1e-3); 1-D raw AAA 1e-11..1e-16. At 1 % noise raw AAA collapses (0.09–0.28) while
  `rat_ls` stays 5–17× ahead of the GP on rational structure (2–4e-3 vs 2–4e-2; resonance 2e-3 vs 0.79). Hold-out
  AAA beats the GP 7× on near_pole at 1 % noise. GP + continuum AAA ≈ GP (a rational compression of the GP, not a gain).
  The Tikhonov denominator stops `rat_ls` blow-ups (additive_d5: 24 → 0.68). The positive-Bernstein denominator fails
  on resonance2d (6.2): positive Bernstein coefficients are sufficient, not necessary, for q > 0, and exclude
  denominators with a near-zero minimum. The GP with a rational mean beats the GP 6× on ridge_pole_d5 at 1 % noise.
- 2026-10-03 · Thesis code, GP on `smooth`, seed 0: noisy-fold CV 3.3 % (published 3.0 ± 0.1) vs clean-truth
  ≈ 1.1 % — the published canonical numbers are mostly the 3 % noise floor (B-01). Full test: E1.
- 2026-10-03 · Fourier-sparse probe, n = 120: CS in a periodic Fourier basis recovers it exactly (NRMSE 0.000), GP
  0.70; wrong basis (cosine) 0.89 — basis match decides (H8).
- 2026-10-03 · Plateau-bump probe: GP max-variance scout ≈ random ≈ model-free maximin (1.04–1.06); LOLA-Voronoi
  0.67, EI 0.77 (B-02 / H2 direction).
- 2026-10-03 · Upscaling XGBoost: gradient NRMSE 122 raw → 1.03 tensor spline → 0.50 smoothing spline, value error
  also improves (H5 direction).
- 2026-10-03 · Multiplicative bridge (= thesis TMF target) blows up (NRMSE 39–48) when the LF passes near zero.
- 2026-10-03 · **NN training optimizer:** deep ensemble trained full-batch with L-BFGS vs Adam: NRMSE 0.004 vs 0.067
  (smooth 2-D, n = 40) and 0.006 vs 0.029 (5-D ridge, n = 80); Barzilai–Borwein 0.131 / 0.016; SGD 0.141 / 0.084.
  At engineering sample sizes the training optimizer can matter more than the network — now an E2 factor.
- 2026-10-03 · SGD-family *design* optimizers (Adam, momentum, BB, Robbins–Monro, Kiefer–Wolfowitz, SPSA) trail
  L-BFGS/CMA-ES on smooth deterministic problems once objective scaling is fixed; their test is noisy gradients (E9).

## 10. Preliminary observations (no new runs; from reading code and data)

- 2026-10-03 · The thesis real FEA cache is intact: 901 runs, 623 usable, ~961 CPU-h. FEM re-runs are unnecessary.
- 2026-10-03 · The cache carries a free LF model (`t_scalar`) at every point, and 15 coarse-mesh runs → MF on real data
  is possible.
- 2026-10-03 · Canonical CV in the thesis is noise-floored (B-01); GP's "win everywhere" must be re-tested before it is
  repeated in the paper.
- 2026-10-03 · The GP-variance scout is mathematically a space-filling rule when θ is fixed (M.8; B-02).
- 2026-10-03 · The thesis `oscillatory` surface (random sampling beat all scouts) is sparse in a Fourier basis — the
  natural first test of the F10 compressed-sensing branch (H8).
- 2026-10-03 · Trees also out-predicted the deep ANN on the author's aircraft-performance data (R² 0.55 vs 0.31), the
  second engineering dataset with this pattern; there, a transformer edged GBT (0.585).
- **D-18 · 2026-11-01 · E8 cost: Smolyak predict cache (results unchanged).** An E8 smoke test of levy_d5 + CatBoost
  took 7 695 s on the laptop. `code/analysis/e8_profile.py` traced 4 328 s of it to the Smolyak upscaler. Its
  predict rebuilt the same 1-D barycentric matrices for each of the 771 combination-technique terms, and each
  finite-difference gradient costs 2d predicts. The matrices are now cached per (axis, level) within each call.
  `tests/test_selfdesign.py` checks the result is bit-identical to the old code (kept inline) on 15 cases at
  d = 2, 5, 10. A single-point predict at d = 5 fell from 94 to 13 ms, and the Smolyak part of the cell from
  4 328 s to 567 s, so the cell now takes about 11 min. E8 is now about 5 Kaggle waves instead of about 24. E14
  results are unaffected. E8 records now include per-optimizer wall time (`t_opt`), which measures time only.
- **D-19 · 2026-11-05 · E9x: E9 widened to all 171 E3/E3x problems (reduced design queued; full design not
  queued).**
  - **Why.** E9 ran 38 of the 171 accuracy problems: 25 E3 core and 13 E3x. It used none of the 10 rational
    (P-RAT) problems and none of the rational learners. That is too few problems to train the selector (E10) on
    optimization outcomes. It also leaves open whether E12's accuracy advantage for rational structure carries over
    to optimization.
  - **Design.** `E9x_optim` (`code/surr/runner.py: exp_E9x_optim`, `e9x_problems`) covers the 133 problems E9 left
    out. These are 47 P-FEAT, 43 P-VLSEd, 25 P-VLSE2, 10 P-RAT, 5 P-THESIS and 3 P-ENG, with d = 1–13. Learners are
    E9's 16 plus `rat_ls` and `rat_ls[reg=tik]`, the two most robust rational learners in E12.
  - **Reduced design (queued).** Shifted instances 0–4, n ∈ {10d, 50d}, noise-free only, with the E9 optimizers,
    budget and checkpoints. That is 24 595 tasks, Kaggle track `e9x`, after E15. All 133 problems have f* for
    instances 0–4; 122 have all five confirmed, and the analysis excludes unconfirmed instances as in E9.
  - **CMA-ES at d = 1.** The `cma` package does not run 1-D problems, so on the 5 one-dimensional problems CMA-ES
    is recorded as an error. Every other optimizer runs (smoke-tested).
  - **Analysis.** `e9_analysis.py E9x` reports E9x alone. `e9_analysis.py all` reports all 171 problems on the
    matched design (E9 restricted to instances 0–4, noise-free). The default E9 report now merges the E9_ipopt
    re-runs; its numbers are otherwise unchanged (diff-checked).
  - **Full design (NOT queued; possible later run).** Instances 0–9 × n ∈ {10d, 50d} × noise {none, additive 1 %},
    as E9. That is about 1 330 × (1 + 4 × 18) ≈ 97 000 tasks, roughly four times E9 on Kaggle. Run it only if
    E9x's noise-free results leave the noise question open for the new problems. To queue it, widen
    `exp_E9x_optim`'s loops into a separate experiment name, so the reduced task keys stay finished.
- **D-20 · 2026-11-05 · E9 cost accounting made explicit (analysis only; no re-runs).** Prompted by the author's
  question: is PSO's first place at 500·d only an effect of the budget?
  - **Scoring is fair at every checkpoint.** `optimizers._Counter` records the incumbent at the moment the
    evaluation count reaches 10d … 500d. Several optimizers expose only iteration limits and run past the cap: on
    the surrogates, IPOPT with finite differences has a median 2.6× and a maximum 10.8× the budget, and IPOPT with
    the model gradient 45 % of runs past the cap. Trust-constr, DIRECT and CMA-ES do the same. This wastes wall time
    but cannot improve a score. Methods that stop early keep their final incumbent.
  - **Model gradients are not counted.** Gradient calls in the `|model` arm are free. L-BFGS-B, SLSQP and basin
    hopping with model gradients use a median 3–6 % of the evaluation budget, so their counts understate their
    cost. E13 covers gradient cost.
  - **Ranking depends on budget.** `e9_analysis.py` §8 reports success at 10d / 50d / 500d with budget used and
    wall time.

    | Setting | Top at 10d (low budget) | Top at 500d |
    |---|---|---|
    | On the true function | L-BFGS-B and SLSQP with model gradients, 0.65 (PSO 0.31) | PSO 0.87, CMA-ES 0.82 |
    | On a surrogate | SLSQP and L-BFGS-B with model gradients, 0.33 at 10d, ≈ their 500d value (PSO 0.18) | PSO 0.35 |

    A single full-budget ranking is therefore not a statement of efficiency. The paper reports the curves.
- **R-E3s/E13 · 2026-11-07 · Results: the tuning sensitivity run and E13 are complete** (`code/analysis/e3s_tuning.py`,
  `e13_analysis.py`; reports `results/E3s_tuning_report.md`, `results/E13_report.md`).
  - **Tuning (36 090 cells paired with their E3 twins).**

    | Learner | Error ratio, tuned / E3 | Cells improved | Fit time |
    |---|---|---|---|
    | CatBoost, 30-trial random search | 0.89 | 75 % | ×86 |
    | XGBoost, 30-trial random search | 0.92 | 76 % | ×16 |
    | MLP ensemble, 10 members | 0.95 | 71 % | ×1.8 |

    All three gains are significant over problems (p < 1e-11). Distance to the per-cell best moves only from
    7.2 to 6.4 (CatBoost), 8.5 to 7.8 (XGBoost) and 5.3 to 5.0 (MLP). The share of cells won against the best
    GP-family config rises by only 1–2 points, to 15 %, 11 % and 12 %. E3's ranking is therefore not an artefact of
    under-tuning the trees and networks. This is the symmetric counterpart of the GP-restart sensitivity run.
  - **E13 (gradients at matched cost).**
    - *Same points:* gradients cut error for every method; the geometric-mean ratio is 0.11 (GE-PCE) to 0.58
      (Sobolev MLP).
    - *At adjoint cost:* with the same method given 2n value-only points, GEK wins 72 % of cells (median ratio
      0.61), Hermite RBF 58 % and Sobolev MLP 70 %; GE-PCE is a wash (52 %).
    - *At finite-difference cost ((d+1)n points):* the gradient version loses for GE-PCE, GEK and Hermite RBF
      (wins in 15–37 % of cells). Sobolev MLP is a wash.
    - *Across learners at 2× cost:* the best gradient learner beats the best value-only one in 56 % of cells. The
      gain is largest noise-free with larger designs (geometric-mean ratio 0.05–0.07, dominated by exactly
      recovered polynomial problems), and small with 1–10 % noise (0.67–0.82).
    - *Where gradients hurt:* rugged problems (Ackley, Levy, Rastrigin, Griewank).
    - *Conclusion:* gradients are worth having when they are adjoint-cheap and the response is smooth. Finite-
      difference gradients are better spent as extra samples.
- **R-E5/E6/E14 · 2026-11-09 · Results: E5, E6 and E14 are complete; E8 is re-queued** (`code/analysis/e5_analysis.py`,
  `e6_analysis.py`, `e14_analysis.py`; reports `results/E5_report.md`, `E6_report.md`, `E14_report.md`).
  - **E8 ran nothing:** all 7 840 tasks errored because the f\* table was not shipped (BUGS N-24). It is re-queued
    after E9b and the E6 re-run.
  - **E6 (multi-fidelity, 16 011 fits).**
    - *Low-fidelity data for free:* with the same HF points, the best MF methods cut error to 0.34–0.37× (AR(1)
      co-kriging, NARGP) and win 83–85 % of cells.
    - *At matched cost:* against the low-fidelity budget spent on extra HF points, no single method wins
      significantly. Co-kriging gives 0.91×, winning 52 %. The best MF method per cell (an oracle) gives 0.71×,
      winning 63 %.
    - *Which pairs pay:* MF wins on linear and shifted pairs (0.4–0.5× for the best method) and loses on every
      nonlinear pair (2.4× or worse). Weak pairs (r = 0.5) are a wash. Matched HF-only is the best choice on 12 of
      27 pairs.
    - *Correlation and data:* a higher low/high correlation r predicts a larger gain, but only moderately
      (Spearman −0.2 to −0.56). MF pays more with n_L / n_H = 4 than with 16 at κ = 10.
    - *Not reliable:* bridge_mult, mf_nn and space_mapping are worse than HF-only at matched cost (3.8–8×).
    - *Bug:* `feature_aug` ran as NARGP (BUGS N-27); its 1 620 tasks are re-queued as track e6fa.
  - **E5 (adaptive sampling, 5 720 designs × 6 deliverables × 3 sizes).**
    - *Only space-filling-like rules beat Sobol', and only slightly:* LOLA-Voronoi 0.91× (p = 0.04), GP IMSE
      0.95×, MEPE 0.97×, sequential maximin 0.97×.
    - *Pure variance scouts lose:* GP max-variance 1.08×, and the tree/boosting committees 1.56–1.73× (they cluster
      points). Random sampling 1.17×.
    - *Matching the deliverable to the scout:* it matters for non-GP scouts. An MLP-ensemble scout gives 0.93× for
      an MLP deliverable but 1.20× for the others; an RF scout gives 1.25× vs 1.70×.
    - *Budget:* the gains of the good scouts grow with budget (LOLA 0.83× at 50d).
    - *Thesis bugs:* this answers B-02 (a GP variance scout is no better than a space-filling design; here it is
      worse) and B-03 (scouts tested beyond the GP deliverable).
    - *Caveat (2026-11-10, BUGS N-28):* E5 scored each batch of d points with one unrefitted scout, so the
      model-based scouts' batches bunched. Their E5 numbers are biased against them; E5x re-runs them with a
      kriging-believer batch. The model-free results (LOLA, maximin, MIPT, random, Sobol') stand.
  - **E14 (self-designing surrogates, 5 040 fits).**
    - *Smolyak sparse grid:* dominant on smooth, low-dimensional, noise-free problems (Branin, Goldstein–Price,
      Rosenbrock, additive_d2: errors of 1e-4 to 1e-5). It loses badly with 1 % noise (3.6–7× the best baseline)
      and on steps and kinks.
    - *TT-cross:* wins on low-rank products (0.01× the best baseline, 61 % of cells) and additive functions, and
      fails elsewhere at small budgets.
    - *Neither replaces a Sobol' design plus a learner:* best per problem is gp 8, smolyak 7, tt_cross 6, pce_lars 4,
      catboost 2, rbf_tps 1.
    - *Selection-guide reading:* both are structure-specific tools. Use them when the structure is known and the
      data are noise-free.
- **D-21 · 2026-11-10 · Literature pass for E5/E6, and the E5x/E6x extensions** (author's request).
  - **What the literature recommends for adaptive global-accuracy sampling.**
    - Fuhg, Fau & Nackenhorst (2021, *Arch. Comput. Methods Eng.* 28, review and benchmark): EIGF and the
      model-free MIPT are reliable and need little tuning. MEPE, SFCVT, MASA, SSA, TEAD and AME reach similar,
      promising results. LOLA and CV-Voronoi converge slowly.
    - Mo et al. (2017, *Water Resour. Res.* 53, TEAD): implemented from the authors' MATLAB.
    - Crombecq et al. (2011, *EJOR* 214, MIPT): sequential space-filling designs as good as the best one-shot
      designs.
    - Toolboxes: BoTorch (`qNegIntegratedPosteriorVariance`) and Emukit (`IntegratedVarianceReduction`,
      `ModelVariance`) ship integrated variance. BoTorch's docs state that a standard GP's posterior variance does not
      depend on y, which is the mechanism behind B-02.
    - Sauer, Gramacy & Higdon (2023, *Technometrics*): with a stationary GP, sequential design can only be
      space-filling; adaptivity needs a nonstationary model (deep GP).
  - **What the literature recommends for multi-fidelity.**
    - Recursive co-kriging (Le Gratiet & Garnier 2014) and NARGP (Perdikaris et al. 2017) are the practical
      defaults. In an independent comparison (Brevault et al. 2020, arXiv 2006.16728), NARGP was more accurate than
      MF-DGP, which has many more hyperparameters. Cutajar et al. (2019) report MF-DGP gains mainly when HF data are
      very scarce.
    - Toal (2015, *SMO* 51): co-kriging needs strongly correlated fidelities; r² > 0.9 is the commonly cited
      threshold, not yet checked in the paper itself.
    - Engineering practice: SMT's MFK; transfer learning of networks.
  - **E5x (2 860 tasks, seeds 0–4):**
    - every model-based E5 scout re-run with the kriging-believer batch (N-28);
    - four methods rated well by Fuhg et al. that E5 lacked: MIPT, TEAD (GP), SFCVT (GP, closed-form LOO), MASA
      (MLP-ensemble committee).
    - The Sobol' control comes from E5's records.
  - **E6x (6 480 tasks, E6's cells):**
    - ar1_rhox (ρ(x) linear, Le Gratiet & Garnier 2014);
    - smt_mfk (SMT's MFK as shipped);
    - mf_transfer_nn (pre-train on LF, fine-tune on HF);
    - cv_select (K-fold CV on the HF points among hf_only, AR1, NARGP, bridge_add, hierarchical kriging).
  - **Toal-style budget rule (from existing records, no new runs):** use co-kriging if the pilot r² ≥ t, else spend
    the LF budget on HF points. Against matched HF-only:
    - t = 0.99: 0.83×, more than 10 % worse in only 4 % of cells;
    - t = 0.9: 0.89×;
    - always co-kriging: 0.91×, but more than 10 % worse in 43 % of cells;
    - the oracle: 0.69×.
    - So a pilot correlation check gives most of the safe gain (`e6_analysis.py` §5).
  - **Not implemented:**
    - deep-GP active learning (Sauer et al. 2023) and MF-DGP (Cutajar et al. 2019): they need the deepgp (R) and
      Emukit/GPy stacks, which are not in the offline Kaggle wheels;
    - hetGP replication designs (Binois et al. 2019): a noisy-sampling question outside E5's design.
  - **Queue:** E9b → E6 feature_aug re-run → E6x → E5x → E8 → E15 → E9x.
- **R-E5x/E6x · 2026-11-15 · Results: E5x, E6x and E9b are complete** (`e5_analysis.py`, `e6_analysis.py`; E9b
  analysis pending).
  - **E5x, the batch fix (seeds 0–4, ratio to Sobol').**

    | Scout | E5 batch | Believer batch |
    |---|---|---|
    | GP max-variance | 1.09 | 0.98 (p = 1.0) |
    | GP IMSE | 0.955 | 0.93 (p = 0.03) |
    | MLP max-variance | 1.15 | 1.07 |
    | Tree/boosting committees | 1.57–1.73 | 1.45–1.67 |

    - GP max-variance becomes a tie with Sobol', as the theory says (B-02: no better than space-filling).
    - The committees stay bad, so their loss is intrinsic, not a batching artefact.
  - **E5x, the new scouts (ratio to Sobol').**
    - TEAD 0.93 and MASA 0.945 sit with the leaders but are not significant. MASA costs ~30 min of design time per
      run.
    - MIPT 0.99; SFCVT 1.04.
    - LOLA-Voronoi (0.91) and believer IMSE (0.93) remain the only significant gains.
    - Matching the deliverable to the scout still matters: an MLP scout gives 0.86 with an MLP deliverable, 1.12
      with the others.
  - **E6x (matched cost).**
    - smt_mfk 0.18× HF-only (wins 67 %, best on 14 of 27 pairs). This needs a control before it is read as an MF
      effect: SMT's kriging (squared exponential + trend) may simply beat our Matérn GP on these smooth pairs. SMT
      KRG HF-only (same points and matched) was added to E6x and runs on the laptop. 114 smt_mfk tasks timed out,
      at the largest n_L.
    - cv_select 0.82 (wins 57 %, but more than 10 % worse in 39 % of cells); ar1_rhox 0.95 (no gain over constant
      ρ, 0.91).
    - mf_transfer_nn 2.65; feature_aug with XGBoost (the corrected N-27 run) 13.5.
    - The pilot-r² ≥ 0.99 rule stays the safest: 0.83, more than 10 % worse in only 4 % of cells.
  - **E8:** the first full wave finished only 252 tasks, the slowest (MLP ensemble at d = 5, ~50 min each, run
    first). Estimate 8–10 waves; max-waves raised to 20.
- **R-analyses · 2026-11-15 · New analysis scripts.** `e9b_analysis.py`, `e3s_gp_restarts.py`, `e2b_learners.py`
  and `e8_analysis.py` (interim-safe); `e9_analysis.py` §7 now takes the truth row from optimizers without free true
  gradients.
  - **E9b (managed loops, 38 problems).**
    - Success at 50d: trust-region model management 0.71, DYCORS 0.67, TuRBO 0.64, EGO 0.62; Sobol'/random 0.28.
      Every loop beats Sobol' (p < 1e-6).
    - At 10d, DYCORS leads (0.58).
    - TR-MM is significantly better than EGO and TuRBO; it ties DYCORS (p = 0.32).
    - Best per problem: TR-MM 17, DYCORS 12, EGO 5, TuRBO 4.
    - DYCORS's loop is 10× cheaper than EGO's (59 s vs 618 s at d = 10).
    - Cost crossover (E9 §7): the best managed loop matches COBYLA run directly on the true function (0.71 vs
      0.72 at 50d), and beats every fit-once surrogate + optimizer (best 0.59). A loop that queries f pays off
      against fitting once; against direct optimization it pays only when evaluations are dear.
    - ego_bootstrap is confounded (N-29).
  - **E3s_gp_restarts (45 000 paired cells).**
    - 5 ML-II restarts give error ratios of 0.89 (gp_se), 0.95 (gp, as_gp) and 0.98 (hetgp) for ~3× the fit time.
    - Fits rescued by more than 2×: 2–6 %.
    - The GP family's lead over the best tree ensemble widens slightly: beats-tree share +1 to +5 points; ratio
      0.50 → 0.47 (gp).
    - So E3's GP-vs-tree margins are conservative, and the 1-restart setting does not change the ranking. This is the
      symmetric counterpart of E3s_tuning (trees tuned: small gains, ranking unchanged).
  - **E2b (screening):** no survey-extension learner beats E2a's per-cell best on the screening grid. Warped GP
    comes closest (best or tied in 16 of 72 cells), then deep GP (10). The P-AAA rational (paaa) is unusable
    (752×). Screening only.
  - **E8 (interim, 252 of 7 840 tasks, MLP ensemble only):**
    - tensor spline m = 12 adds little error (NRMSE ×1.07) and lowers optimizer regret (paired ratio 0.59,
      p = 0.02);
    - P-spline direct and the subsample ensemble hurt;
    - m = 24 tensor and smoothing splines are infeasible at d = 5.
    - The tree learners (the H5 question) have not run yet.
- **D-22 · 2026-11-15 · E9x full design queued** (author's request; the full design in D-19).
  - **What:** `E9xf_optim` is the complement of the reduced E9x: instances 5–9 at both noise levels plus instances 0–4
    with 1 % noise, 72 455 tasks. Together with E9x (24 595) this is exactly E9's design on the 133 new problems:
    97 050 tasks, no overlap (checked).
  - **Analysis views:** `e9_analysis.py E9xfull` covers the 133 new problems on the full design; `allfull` covers
    all 171 problems on E9's full design.
  - **Queue:** track `e9xf` starts after E9x.
  - **Cost:** E9 completed ~1 200 tasks per Kaggle wave (≈ 20 waves, 11 days), so E9x needs ≈ 20 waves (max-waves
    raised from 12, which would have stopped it partway, to 25) and E9xf ≈ 60 waves (max-waves 70), about a month
    of Kaggle after E8, E15 and E9x.
- **R-E6 control · 2026-11-17 · The smt_mfk gain is mostly a genuine multi-fidelity effect** (E6 report §1b;
  control = SMT KRG on HF points only, 3 240 laptop fits).
  - *SMT kriging vs our GP, HF only:* 0.83× at the same points (p = 0.55) and 0.65× at matched cost (p = 0.04).
  - *MFK vs SMT kriging at matched cost:* 0.28×, winning 69 % of cells (p = 7e-4). By family: linear 0.16, mf2 0.20,
    shifted 0.28, weak 0.30, nonlinear 1.19 (loses, as every MF method does).
  - *Decomposition:* 0.65 × 0.28 ≈ 0.18, the headline smt_mfk ratio.
  - *Open:* our own AR(1), the same model, gives only 0.91× (BUGS N-30), so the implementation matters as much as
    the method.
  - *Best per pair:* smt_mfk 13 of 27; SMT kriging HF-only 4; our GP HF-only 3.
- **D-23 · 2026-11-19 · Rounding-noise change in E8: batched finite-difference gradient on the self-designed
  upscalers** (author's decision; an exception to the bit-identical rule for speed-ups).
  - **Change:** `upscalers._SelfDesigned.grad` (Smolyak grid, TT grid) evaluates all 2d central-difference points in
    one `predict` call instead of 2d calls. Smolyak's predict has a fixed ~11 ms cost per call (a Python loop over
    ~800 combination terms), so the gradient goes from 116 ms to 12.6 ms per point. Optimizing on the Smolyak
    upscaler was 77 % of E8's task time; E8's remaining time should fall from ~11 days to ~4–5.
  - **Rounding noise, not a method change:** numpy's contractions round differently with batch size. Predictions
    differ at ~1e-14 relative and the gradients by ≤ 1.2e-9 absolute (test
    `test_selfdesigned_batched_grad_within_rounding`). The unbatched predict already varied by ~1.4e-14 with batch
    size. The mathematics (central differences, h = 1e-5) is unchanged.
  - **Traceability:** E8 records made with the new code carry `grad_batched=True`. The 2 283 earlier E8 tasks keep
    the old rounding. A regret can differ between the two only where an optimizer's path is sensitive to 1e-9
    gradient perturbations (chaotic first-order paths), which is noise of the same kind as seed-to-seed spread.
    Other upscalers and learners are unaffected.
- **R-E4 R-AIR · 2026-11-26 · Results: the R-AIR bias arm is complete** (6 399 fits, 20 paired splits; `pce_lars`
  infeasible, N-31; `e4_analysis.py`).
  - *Extra-trees win the two harder targets in every setting and metric:*
    - Fuel weight fraction: NRMSE 0.31–0.40;
    - Payload weight fraction: 0.40–0.54;
    - CatBoost is 3–11 % behind; the GP is 4–43 % behind, worst under weighting.
  - *Empty weight fraction:* the winner changes with the setting (ok_variogram, ens_press, extra-trees, SVR), all
    within a few percent, and NRMSE is 0.73–0.91 (little signal).
  - *Debiasing reshuffles the middle of the ranking but not the top:* Spearman correlation between settings
    0.70–0.86.
  - *Reading:* on real tabular engineering data with mixed engine types, trees beat the GP family, as the thesis
    found. This is the real-data counterpart of E3's "no universal winner, but predictable": E3's trees win on
    discontinuities and regime changes, which engine-type mixtures are.
- **R-E8 · 2026-11-26 · Results: E8 is complete** (7 760 ok, 80 timeouts; `e8_analysis.py`, `results/E8_report.md`).
  - **H5, smoothing a tree for optimization: yes, a lot, but not to GP level.** True upscalers of the tree
    predictions cut optimizer regret (paired, same optimizer and task, all p < 0.03):
    - pou_quadratics: 0.05–0.07×;
    - smoothing spline (d = 2): 0.18–0.26×;
    - tensor spline m = 12: 0.34–0.36×;
    - TT and Smolyak grids: 0.45–0.81×.
    - The tree's gradient error falls from 1.3–6.1 to 0.6–0.9 (NRMSE), at an accuracy cost of +0–47 %.
  - **Success at 200d (best optimizer):**

    | Learner | Raw | Best true upscaler |
    |---|---|---|
    | CatBoost | 0.27 | 0.41 |
    | XGBoost | 0.23 | 0.38 |
    | Random forest | 0.30 | 0.47 |
    | GP (no upscaler) | 0.54 | — |
    | MLP ensemble (no upscaler) | 0.55 | — |

    A smoothed tree is a usable optimizer-facing surrogate, but choosing a smooth learner in the first place is
    still better.
  - **Smooth learners gain nothing:** GP, PCE and RBF upscaled are 0.96–1.23× raw (n.s. or worse); the MLP gains
    a little from grids (0.61–0.68×).
  - **The model-ignoring baselines** (`pspline_direct`, `subsample_ensemble`) refit the data, so they score the same
    for every learner (success 0.35 and 0.47–0.48). The subsample cubic-RBF ensemble beats every smoothed tree, which
    says "replace the tree" rather than "smooth it".
  - **PCE:** its large accuracy ratios under the splines (21–121×) come from near-exact PCE fits (errors ~1e-14) to
    which any upscaler adds ~1e-4; they are not a failure of the splines.
  - **Cost:** Smolyak build 58 s and 440 µs per evaluation; the others are under 11 s and under 30 µs.
- **R-E15 · 2026-11-28 · Results: E15 is complete** (8 915 ok, 149 timeouts, 56 errors; `e15_analysis.py`).
  - **The plain interface wins on smooth surrogates.** Mean + L-BFGS-B or CMA-ES is as good as anything on GP,
    network and ensemble surrogates (success 0.44–0.49). Pessimistic, distance-guarded, Langevin, smoothed-Adam and
    consensus-based (CBO) searches are worse on those: paired regret 1.2–26× that of mean + L-BFGS-B.
  - **Exact global optimization of the model does not help.**
    - Certified GP branch-and-bound (77 % certified) gives 1.07× the regret of multistart L-BFGS-B. The model's
      global optimum is no better a design than a good local one.
    - It also over-promises most often (74 % of picks): the optimizer's curse in its purest form.
  - **Trees are the exception:**
    - MILP over the tree ensemble (88 % certified) halves the regret of L-BFGS-B (0.56×; 0.51× when certified), as do
      CMA-ES (0.55×) and smoothed Adam (0.40×);
    - but trees still succeed only 13–19 % of the time, against 44–49 % for smooth surrogates (the E8 conclusion
      again).
  - **ReLU MILP:** the ReLU network itself is weaker. Its exact optimum gives 2.08× the regret of L-BFGS-B on the
    smooth MLP, and uncertified solves are 15× worse.
  - **Thompson sampling over ensemble members** helps ensembles of surrogates (0.56×) and hurts networks and trees.
- **D-24 · 2026-11-28 · Extensions across the study, with every method added since each experiment was designed**
  (author's request: "go for all of them", carrying the methods from the other extensions into each).
  - **E11_mf (laptop, real data; 1 680 tasks):** E6's question on R-FEA. The free scalar model (log t_scalar, known
    at all 623 runs) is the low fidelity; n_H ∈ {20, 40, 60, 140} × 30 E11 splits. Methods: every E6/E6x method,
    SMT kriging HF-only, and the all-switches AR(1) of E6_abl. Each task records the pilot r², so E6's r² rule is
    scored too (`e11_analysis.py`). Smoke test: smt_mfk at n_H = 20 gives relative RMSE 0.23, against 0.38 for the
    scalar model alone.
  - **E11_al (laptop; 280 tasks, not yet run):**
    - kriging-believer batches from the start (N-28 also applied here);
    - E5x's scouts added: MLP-ensemble variance, MIPT, TEAD, SFCVT, MASA;
    - deliverables gain RBF-TPS, extra-trees (R-AIR's winner) and SMT kriging.
  - **E6_abl (Kaggle; 8 100 tasks, BUGS N-30):** ar1_cokriging on every E6 cell with each switch toward SMT's MFK,
    alone and together: squared-exponential kernel, centred δ (constant trend), 5 restarts, fixed nugget 1e-10.
    The default reproduces E6. On one smoke cell, all switches together match smt_mfk (1.9e-4 vs 1.8e-4, against
    5.1e-3 for the default).
  - **E9b_ctrl (Kaggle; 300 tasks, BUGS N-29):** `ego_c300`, plain EGO with ego_bootstrap's 300-candidate, no-polish
    acquisition, on ego_bootstrap's subset. The bootstrap variance and the acquisition search are separated in
    `e9b_analysis.py` §5.
  - **E8n (Kaggle; 105 tasks):** the Sec. 8b complexity check at large n.
    - Learners and sizes: exact GP at n ∈ {500, 1 000, 2 000, 5 000}; sparse GP at n ∈ {1e4, 3e4, 1e5}; d = 2–8.
    - Measured per task: c_M at batch 1 and 4 096, c_M with sd, and every upscaler's build time, c_U and accuracy.
    - The E7 compression sub-study runs inside it: TT-SVD and Tucker/HOSVD of the dense grid at ranks 2–16, with
      storage, evaluation cost and error (`surr/compress.py`). Smoke test (2-D): rank 4 matches the full grid with
      a third of the storage.
    - `e8n_analysis.py` fits log-log slopes against the predicted exponents and computes the break-even budget N*.
  - **E4_mechanisms (moved to Kaggle; 39 520 tasks):** synthetic (P-FEAT), so it no longer waits weeks behind the
    laptop queue. Before its first run it gains SMT kriging, ens_press and rat_ls.
  - **E7 (H8; the plan item that never ran):**
    - `E7_large` (14 400): 30 learners on 12 problems at n ∈ {1e3, 3e3, 1e4, 3e4} × noise. The learners are the F10
      change-of-basis / co-learning methods plus references and every learner added since (rational, SMT kriging,
      ensembles, TabPFN).
    - `E7_data` (10 800): the same learners on the 9 OpenML-CTR23 datasets (data/public/ctr23, fetched with the
      author's permission) at n_train ∈ {1e3, 3e3, 1e4, 3e4} × 10 splits.
    - Learners past their size limits are recorded as infeasible (bound by cost). `e7_analysis.py` covers rank by n,
      on-basis vs off-basis (H8), the data arm and fit-time scaling.
  - **Queue.**
    - Kaggle, after E9x: E6_abl → E9b_ctrl → E8n → E4_mechanisms → E7_large → E7_data → E9xf.
    - Laptop: E11_fea → E11_mf → E11_al → E10 features.
    - E10 (the selector) is to be re-planned once these finish, so that it trains on the extended outcomes.
  - **Smoke tests:** `code/tests/test_extensions_d24.py`, one task of every new kind.
- **D-25 · 2026-12-07 · ANOVA: the variance decomposition of the benchmark, and ANOVA-structured learners**
  (author's request, both parts).
  - **Analysis (`code/analysis/anova_decomp.py`; the "explaining variation" item of MATHEMATICS §9 / PLAN 2.8,
    planned but never done).** Classical factorial ANOVA on a complete block (method M × problem P × samples per
    dimension N × noise S; seeds as replication; Möbius decomposition), a cross-validated predictability test, and
    fANOVA (Hutter et al. 2014) of a boosted performance model.
    - *E3 (39 methods × 79 problems × N ∈ {5, 10, 20, 50, 100} × S ∈ {none, 1 %, 10 % additive}; log NRMSE):*
      - problem 24 %, M×P 18 %, seed 14 %, M 11 %, N 9 %, M×P×N 7 %, M×P×S 5 %, M×N 4 %;
      - all method interactions together 37 %, 3.4× the method main effect: **no universal winner**, quantified.
      - The noise-type block (21 problems × 11 noise settings) agrees: M×P 15 % > M 14 %; noise type adds little
        (S and its interactions ≤ 2 % each).
      - **Predictable:** a boosted model of (method, category, d, N, S) predicts 61 % of the method-dependent
        variance for unseen problems and 40 % for unseen problem categories, against 22 % for a single best method.
      - fANOVA: category 25 %, method 17 %, N 11 %, method × category 11 %, method × N 8 %.
    - *E9 (13 surrogates × 38 problems × 2 × 2; log regret at 500d, best fixed optimizer per surrogate):*
      - problem 49 %, instance 34 %, M×P 10 %, M 3 %: no universal winner, and the surrogate matters less than the
        problem.
      - **Not predictable from category and d alone:** CV R² 13 % (unseen problem) and 4 % (unseen category), below
        the 20 % of a single best surrogate.
      - The optimization selector needs the landscape (ELA) features of E10, which are not yet computed. This is a
        design requirement for E10, recorded here.
  - **Learners (`surr/learners/anova.py`, `surr/selfdesign.CutHDMR`):**
    - `gp_add1`, `gp_add2`, `gp_anova`: additive / ANOVA-kernel GPs, order kernels by Newton–Girard, ML-II in torch;
    - `rs_hdmr`: first- and second-order Legendre components, ridge by CV;
    - `cut_hdmr`: self-designing second-order cut-HDMR with nested Chebyshev cuts, the budget split so the
      second-order grid never coarsens the first-order cuts.
    - Smoke tests: gp_add1 on additive_d5 at n = 200 gives NRMSE 9e-5 against 0.13 for the GP; gp_anova equals or
      beats the GP on smooth and ridge probes; cut_hdmr is exact (1e-15) on functions of at most second order and on
      additive_d10 from 200 evaluations.
  - **Runs.**
    - `E16_anova` (45 160 tasks): the four learners on E3's cells, seeds 0–4, paired with every E3 method
      (`e16_analysis.py`).
    - `E14x_cut_hdmr` (504): on E14's cells, paired with Smolyak and TT (`e14_analysis.py`).
    - Also added before those experiments run: gp_add2, gp_anova and rs_hdmr to E7; gp_add1 and gp_anova to E4
      mechanisms (rotation destroys additive structure; uninformative inputs test their ARD).
    - Queue: … → E7_data → E16 → E14x → E9xf.
- **D-26 · 2026-12-07 · Papers updated with the results so far** (author's request).
  - **Review (`paper/`, 39 pp.):**
    - the literature brought in since: Fuhg et al.'s recommendations, MIPT, SFCVT, MASA, ALM vs ALC, deep-GP active
      learning, toolbox defaults and batch fantasising (§3); SMT MFK, implementation dependence, NARGP vs MF-DGP and
      transfer learning (§4); a new ANOVA/HDMR paragraph (§2); benchmark methodology (variance decomposition, fANOVA,
      CTR23) and the pointer to the companion paper (§9);
    - the abstract now mentions ANOVA/HDMR, the complexity analysis and the companion paper.
  - **Study paper (new, `paper_results/`, 13 pp., interim):**
    - abstract, introduction and design (with the experiments table);
    - accuracy: errata, E3 selection, E3s sensitivity, the ANOVA decomposition table, E12–E14;
    - sampling and multi-fidelity: the E5x table, the E6/E6x table, the SMT control and the pilot-r² rule;
    - optimization: E9 with its ANOVA, interim E9x, E9b, E8 and E15;
    - real data: R-AIR, plus R-FEA and E7 in progress;
    - a preliminary selection guide, threats to validity and the status of the remaining runs.
  - Both share `paper/refs.bib` (9 entries added; those marked ○ in SOURCES are still to verify). Both build with no
    undefined references.
- **D-27 · 2026-12-08 · Linear mixed-effects model** (author's question; statsmodels 0.15.0, patsy 1.0.3 installed).
  - `code/analysis/lmm.py`, reports `results/LMM_{E3,E9}_report.md`: cell means of log error / log regret;
    random intercepts for problem and for method within problem (REML).
    - M0 = method + log N + log d + C(S).
    - M1 adds method × (log N, log d) and method-specific noise slopes.
    - The common noise effect is carried by C(S): the noise level is a function of S, and in E9 (two settings) the two
      are collinear. Noise slopes are therefore relative to gp.
  - **E3** (41 methods, 82 problems):
    - shares P 0.37, M×P 0.23, residual 0.40;
    - σ_MP 0.77 against 0.67 for the main-effect spread (1.3× in variance);
    - slopes explain 11% of σ²_MP, and category (LOPO on BLUPs) a further 5%;
    - main effects relative to gp: smt_krg 0.76, smt_kpls 0.84, trees 3.2–3.7, idw 8.2, gmdh 26 (SE 0.13).
  - **E9** (16 methods, 38 problems):
    - shares P 0.51, M×P 0.10, residual 0.39;
    - σ²_MP is 3.2× the main-effect variance;
    - slopes explain 0%; category LOPO R² −0.19;
    - main effects relative to gp: smt_krg 0.46, ens 0.79, krr 4.0, mars 10, lgbm 11, catboost 18, idw 41 (SE 0.57).
  - Reading: this agrees with the ANOVA. The boosted-model predictability (61%) lies in nonlinear interactions, not in
    linear trends. Added to the study paper (§3, table `tab:lmm`; §5).
- **D-28 · 2026-12-08 · Nonlinear mixed models and the predictability ladder** (author's request; gpboost 1.8.0
  installed).
  - **Script and reports:** `code/analysis/nlmm.py` writes `results/LMMS_{E3,E9}_report.md` (spline mixed model) and
    `results/LADDER_{E3,E9}_report.md`.
  - **Spline mixed model M2:**
    - specification: method × (B-spline log N df 4, log d df 3, C(S)), same random effects as D-27; a factor with
      three or fewer values stays linear;
    - E3: removes 17% of σ²_MP (linear M1: 11%), and category on the BLUPs adds 12% (M1: 5%);
    - E9: 0%.
  - **Predictability ladder:**
    - target: R = y − cell mean over methods, scored on identical GroupKFold folds, with predictions centred within
      cells;
    - linear rungs are ridge-fitted with penalty 1, because the category dummies are collinear with the
      dimension terms (d is constant per problem).
  - **E3, unseen problems:**
    - best single method 0.22;
    - + linear trends 0.34;
    - + splines 0.38;
    - + method × category 0.47;
    - LightGBM 0.48 without category, 0.62 with it (reproduces the anova_decomp 0.61);
    - GPBoost 0.47 without category, 0.55 with it.
  - **E3, unseen categories:** LightGBM without category is best at 0.45.
  - **E9:** nothing beats the best single method (0.08 for unseen problems).
  - **GPBoost random-effect variances, in sample:**
    - E3: σ²_MP falls by 16% without category and 36% with it, but the with-category residual 0.15 shows that
      the trees fit cell noise, so the CV numbers are the ones to use;
    - E9: σ²_MP grows.
  - **Reading:**
    - most of the predictable method dependence is per-method trends in N, d and noise, plus per-method category
      effects;
    - about a quarter (0.15 of 0.62) is category × design-factor interaction;
    - this corrects the D-27 reading ("mostly nonlinear interactions").
  - **Study paper:** §3 paragraph and `tab:ladder` added, `tab:lmm` extended, and §5 updated.
- **R-notes · 2026-12-09 · Results in from E9x, E6_abl, E9b_ctrl, E8n, E11_fea and E11_mf** (reports regenerated).
  - **E9x** (130 problems, 23,176 tasks):
    - smt_krg best: average success 0.49 against 0.71 on the true function;
    - 86 distinct best surrogate–optimizer pairs;
    - accuracy–regret ρ median 0.55;
    - surrogate gradient beats finite differences (strongest for mlp_ens 0.19, smt_kpls 0.21, smt_krg 0.28);
    - optimizing the surrogate beats the best training point in 63% of tasks;
    - at matched true evaluations, SLSQP+FD on f is best (0.74 at 50d), then tr_model_mgmt 0.71, then fit-once
      smt_krg 0.64.
  - **E6_abl** (AR(1) switches, against the default ar1_cokriging):
    - kernel=se 0.77; nugget=fixed 0.86; center and restarts ≈1 (n.s.);
    - all four together 0.38 — more than the product of the singles — but still 2.0× smt_mfk's error.
    - The remaining gap is not explained by these four choices.
  - **E9b_ctrl** (ego_c300 = plain EGO with the 300-candidate acquisition search):
    - bootstrapped EGO's deficit comes from the acquisition search (ego_c300/ego 9–22×);
    - the bootstrap variance itself is ≈ neutral (0.96–1.44 against ego_c300).
  - **E8n:**
    - exact-GP batch-1 cost is flat at ~0.3–0.5 ms up to n = 5000 (overhead-dominated), so upscalers give only
      1–4×;
    - the sparse GP's batch-1 cost grows with n (slope 1.2–1.5, not ≈0), reaching 0.5–0.9 s per point at
      n = 1e5;
    - there tt_grid gives a 616× speed-up, break-even after ~19 evaluations, with added error 0.0015 against the
      model's 0.0018 (d = 8);
    - Tucker r = 4 keeps full-grid accuracy at d = 3 with ~40× less storage.
  - **E11_fea:**
    - n = all: catboost best (0.103); n = 140: catboost via tmf (0.126); n = 60: ens_press (0.144);
    - aug beats direct (geo 0.93, 70% of learners, p = 0.013);
    - transfer ρ between the E3 and R-FEA rankings = 0.33.
    - The paired table now drops failed (non-finite) fits; the AL comparison waits for E11_al's random baseline.
  - **E11_mf** (free scalar model as the low fidelity, real FEA):
    - MF gains are small and only at small n_H: mf_transfer_nn 0.86, mf_nn 0.87 and ar1_rhox 0.89 at n_H = 20,
      all ≈1 by 140;
    - smt_mfk 1.09–1.29, and ar1[all switches] 1.10–1.58 — the best synthetic configurations are the worst on
      real data;
    - the pilot-r² ≥ 0.99 rule never uses MF here (ratio 1.00): safe;
    - nargp is most often better than HF-only (57–73% of splits).
- **D-29 · 2026-12-09 · Why R-FEA favours trees and penalises SMT's MFK; R-FEA among the synthetic problems**
  (author's question).
  - **Diagnosis** (aggregate statistics only; the data stay on the laptop):
    - **solver noise:** along constant-(T_wall, R) lines, log t_fem scatters by 6.7% about a quadratic in log p,
      independently from run to run (lag-1 step correlation −0.45); D_at_t at the sized thickness is uncorrelated
      between neighbours; 23% of t_fem values are tied (bisection steps).
    - **GP over-smooths:** the ML nugget is 3× the local jitter (0.018 against 0.006 standardised). The design is
      clustered (89% of runs on five T_wall levels).
    - **10-fold CV, all runs:** RBF 0.121, Matérn-3/2 0.117, Matérn-1/2 0.112, CatBoost 0.102.
    - **Densest plane alone, 2-D:** GP 0.158, CatBoost 0.124.
    - **Ruled out:**
      - level offsets per input level explain only 2.5–9.5% of the GP's residual;
      - the mesh is fixed for every run (n_prof 60, n_z 12);
      - the quantisation steps are small (median 0.5%).
  - **SMT:**
    - smt_krg uses eval_noise=True and sits with the GP (0.121 against 0.119);
    - SMT's MFK default interpolates, as does AR(1)[all switches] (nugget fixed at 1e-10);
    - both win on the noise-free synthetic pairs and lose on R-FEA.
    - Added `SMTMFK(eval_noise=…)` (default False reproduces) and an E11_mf variant `smt_mfk[eval_noise]` (120 tasks):
      ratio to HF-only 0.91 / 0.95 / 1.02 / 1.02 at n_H 20 / 40 / 60 / 140, against 1.16 / 1.19 / 1.29 / 1.09
      without. Confirmed.
  - **Similarity** (`code/analysis/e11_similarity.py`, report `results/E11_similarity.md`):
    - method: the E10 selector features (refactored into `features_xy`, verified identical) for R-FEA training sets
      and E3 cells at matched m (20 / 50 / 100), noise none / additive / numerical at 1% and 10%, seeds 0–2. Cached in
      `results/E10_features.csv` (E10 reuses it); sets with n > 1000 are skipped, as in E10.
    - nearest cells: rotated_ridge_d2 (10% additive), then thesis_cliff (10% additive / numerical), then monotone_d2.
    - R-FEA profile: r2_lin 0.97, eff_dim90 = 1, ties 0.23, kurtosis −1.2.
    - **Transfer:** ρ with the R-FEA ranking for the 5 nearest cells 0.53 / 0.57 / 0.31 (n 60 / 140 / all), against
      0.56 / 0.59 / 0.35 for all cells and 0.55 / 0.54 / 0.35 for 5 random cells. Resemblance does not help.
    - **Reading:** the features see the 97% trend, while the ranking is decided by the residual. E10 should add features
      of the residual of a simple trend (linear/quadratic): its noise level and roughness.
  - **Study paper:** §6 R-FEA rewritten (learners, mechanism, MF reversal, similarity); guide rows for solver noise and
    noisy low fidelities; §4 ablation, §5 E9x full / E9b control / E8n, limitations, status and the abstract updated.
- **D-30 · 2026-12-11 · Sized outputs are optimizer outputs: short note, sizing test problems, split dependence**
  (author's request).
  - **Test problems** (`code/surr/problems/sizing.py`, own registry SIZING; `problems.get` finds them; no existing
    experiment's problem list changes). Each has a `.clean` exact closed form and an observed variant through an
    emulated solver:
    - **sz_vessel** (d = 3): max(yield, buckling) with a temperature table; bisection on a ±15% rippled utilisation
      (14 halvings, fixed bracket). Scatter 5.5%, ties 26%, yield governs about half the domain; low fidelity
      `vessel_low`.
    - **sz_vessel_campaign**: adds a ripple shared per pressure level (amplitude 0.15) to an independent ripple (0.12).
    - **sz_panel** (d = 4): lightest panel over 0–10 stiffeners; the output jumps.
    - **sz_pipe_d / sz_pipe_c** (d = 4): golden-section search on a ±1% rippled cost; the argmin carries 2.6% scatter
      and the value 0.3% (envelope theorem).
  - **Validation** (`code/analysis/sizing_check.py`, `results/SIZING_report.md`, raw in `results/raw/SIZING`):
    - **MF on sz_vessel:** smt_mfk 1.20 / 1.29 / 1.41 against HF-only, smt_mfk[eval_noise] 0.79 / 0.85 / 0.96 —
      reproduces R-FEA.
    - **GP nugget / scatter variance:** vessel 0.95, panel 5.0.
    - **Learners on Sobol' designs:** the GP family is best on every problem and size; trees never win.
    - **Clustered R-FEA-like pool** (623 runs, random vs level-held-out splits): the GP family still wins. On the
      campaign variant CatBoost's error rises 0.074 → 0.087 when levels are held out, the GP's 0.069 → 0.070.
    - **Similarity to R-FEA:** sz_pipe_d is nearest (rank 1–7); sz_vessel ranks 10–41.
  - **R-FEA split dependence** (`code/analysis/e11_levelsplit.py`, `results/E11_levelsplit.md`; 10-fold, all runs):
    - random split: catboost is best (0.103);
    - pressure levels held out: rbf_tps 0.134, ens_press 0.142, hetgp 0.142, catboost 0.173, gp 0.195, xgb 0.206,
      extratrees 0.217, rf 0.267;
    - radius levels held out: extratrees 0.125, rbf 0.126, ens 0.127.
    - **Correction to D-29's reading:** the trees' lead on R-FEA is a property of the random split (level-tied
      structure), not of the noise or non-stationarity. The emulated per-level offsets are too small to reproduce it,
      and its source is not identified.
  - **Papers:**
    - Short note `paper_note/` (5 pp.).
    - Study paper: §6 (`tab:levelsplit`), the guide row and the abstract qualified.
    - Bib: Moré & Wild 2011, Forrester et al. 2006, Gramacy & Lee 2012 (verified).
- **2026-12-12 · E11_al complete; E10 feature step fixed.**
  - **E11 retrospective active learning** (relative RMSE vs random selection from the 623 runs, at 30 / 60 / 140 runs):
    - gp:imse_alc 0.79 / 0.81 / 0.91; seq_maximin 0.83 / 0.83 / 0.95;
    - all scouts 0.90–1.02 at 140;
    - tree committee 1.23 / 1.13 / 0.97 and qrf 1.27 / 1.26 / 1.02 are worse than random at small n.
    - The random reference is weaker than E5's Sobol' reference; the maximin result shows part of the gain is space
      filling. In the paper at §6.
  - **E10_features:** exited 1 on every queue retry. One worker dying (cause not identified; about 1 in 10 000
    datasets) broke the whole process pool. `build` now keeps 2×workers in flight, restarts the pool on a break,
    retries in-flight datasets and skips one in flight at three breaks (`results/E10_features_skipped.txt`).
    Feature values are unchanged.
  - **Kaggle 429 loop:** finished tracks (E9x, E6_abl, E9b_ctrl, E8n) restarted every 30 min by the scheduled task
    and re-pulled every shard on resume. When a pull hit Kaggle's rate limit they retried it every 10 min forever,
    which kept every track rate-limited (E7_large and E4_mechanisms stuck on "not fetched").
    - `waves.py` now skips the resume pull when the dry run shows every task merged locally, and stops retrying a
      failed pull once that holds.
    - The four finished drivers were stopped; the scheduler restarts them on the new code, and they exit.
