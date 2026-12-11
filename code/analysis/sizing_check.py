"""Do the sizing test problems (surr/problems/sizing.py, P-SIZE) reproduce what R-FEA showed? (STUDY D-30)

For each observed sizing problem: Sobol' designs (log axes sampled log-uniformly, as R-FEA's pressure), n ∈ {60, 140,
500}, 10 seeds; learners fitted to log y, scored on 2000 Sobol' test points by relative RMSE against
  observed   the solver output (what R-FEA's test set is) and
  clean      the exact closed form (what a designer wants).
Plus, per problem: the solver jitter (sd of log observed/clean), tied values, and the GP's maximum-likelihood nugget
against the jitter variance (both standardised by var(log y)).
Multi-fidelity on sz_vessel with its closed-form low fidelity (membrane formula, known everywhere): HF-only GP, SMT MFK
with its default (interpolating) and with eval_noise, AR(1) co-kriging, NARGP; n_H ∈ {20, 40, 140}.
Similarity: the E10 selector features of each problem's training sets (n = 60 / 140 / 498, as R-FEA) placed among the
E3 cells at matched density (standardisation as e11_similarity), distance to R-FEA and rank among all cells.

    python code/analysis/sizing_check.py [--workers 6]
Writes results/SIZING_report.md.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "code" / "analysis"))

PROBS = ["sz_vessel", "sz_panel", "sz_pipe_d", "sz_pipe_c"]
NS, SEEDS = (60, 140, 500), range(10)
LEARNERS = ["gp", "hetgp", "smt_krg", "ens_press", "rbf_tps", "catboost", "extratrees", "xgb"]
MF = [("hf_only", {}), ("smt_mfk", {}), ("smt_mfk", {"eval_noise": True}), ("ar1_cokriging", {}), ("nargp", {})]
NH = (20, 40, 140)


def to_x(p, U):
    lo, hi = p.bounds[:, 0], p.bounds[:, 1]
    X = lo + U * (hi - lo)
    for j in getattr(p, "log_axes", ()):
        X[:, j] = np.exp(np.log(lo[j]) + U[:, j] * (np.log(hi[j]) - np.log(lo[j])))
    return X


def design(p, n, seed):
    from surr import samplers as S
    return S.make("sobol", n, p.d, seed=seed)


def test_set(p):
    from surr import samplers as S
    U = S.sobol(2000, p.d, seed=99_999)
    X = to_x(p, U)
    return U, p(X), p.clean(X)


def rel(pred_log, y):
    return float(np.sqrt(np.mean(((np.exp(pred_log) - y) / y) ** 2)))


def fit_one(args):
    import warnings
    warnings.filterwarnings("ignore")
    from surr import problems as P
    from surr.learners import make
    name, learner, n, seed = args
    p = P.get(name)
    U = design(p, n, seed)
    y = p(to_x(p, U))
    Ut, yt, ct = test_set(p)
    try:
        m = make(learner, seed=seed).fit(U, np.log(y))
        lp = m.predict(Ut)
        return dict(problem=name, learner=learner, n=n, seed=seed, observed=rel(lp, yt), clean=rel(lp, ct))
    except Exception as e:
        return dict(problem=name, learner=learner, n=n, seed=seed, error=repr(e)[:120])


def fit_mf(args):
    import warnings
    warnings.filterwarnings("ignore")
    from surr import multifidelity as M, problems as P
    from surr.problems.sizing import vessel_low
    method, kw, nh, seed = args
    p = P.get("sz_vessel")
    UL = design(p, 498, 1000 + seed)                                       # the free low fidelity, dense
    XL = to_x(p, UL)
    UH = UL[np.random.default_rng(seed).choice(len(UL), nh, replace=False)]
    Ut, yt, ct = test_set(p)
    try:
        m = M.make_mf(method, seed=seed, **kw).fit(UL, np.log(vessel_low(XL)), UH, np.log(p(to_x(p, UH))))
        lp = m.predict(Ut)
        lab = method + ("[eval_noise]" if kw.get("eval_noise") else "")
        return dict(method=lab, nH=nh, seed=seed, observed=rel(lp, yt), clean=rel(lp, ct))
    except Exception as e:
        return dict(method=method, nH=nh, seed=seed, error=repr(e)[:120])


def clustered_pool(p, seed, n_pool=623):
    """An R-FEA-like design on the unit cube (axes 0, 1 in-plane, axis 2 the 'temperature' of a 3-input problem; for
    d = 4 the fourth input is drawn uniformly per plane point). 89 % of runs on five levels of the last input axis
    (shares as R-FEA's five largest), each plane a partial 40 × 40 grid filled by whole lines (constant first or second
    input, every third grid step) and scattered grid points; 11 % scattered in the cube. Same pool for train and test,
    as R-FEA's random 80/20 split of its runs."""
    rng = np.random.default_rng(seed)
    g = (np.arange(40) + 0.5) / 40
    shares = np.array([219, 130, 74, 69, 65]) / 623
    levels = rng.uniform(0.02, 0.98, 5)
    pts = []
    for lev, sh in zip(levels, shares):
        m = int(round(sh * n_pool))
        P = []
        while len(P) < m:
            kind = rng.random()
            if kind < 0.35:                                                   # a line in the second input
                i = rng.integers(40); P += [(g[i], g[j]) for j in range(rng.integers(3), 40, 3)]
            elif kind < 0.7:                                                  # a line in the first input
                j = rng.integers(40); P += [(g[i], g[j]) for i in range(rng.integers(3), 40, 3)]
            else:
                P += [(g[rng.integers(40)], g[rng.integers(40)]) for _ in range(5)]
        P = np.array(P[:m])
        pts.append(np.column_stack([P, np.full(m, lev)]))
    U = np.vstack(pts)
    U = np.vstack([U, rng.uniform(size=(n_pool - len(U), 3))])
    if p.d == 4:                                                           # sz_panel/pipe: 4th input per point
        U = np.column_stack([U, rng.uniform(size=len(U))])
    # the plane axis is the problem's temperature-like input: sz_vessel T (2), sz_panel T (3), pipe v_max (3)
    order = [0, 1, 2] if p.d == 3 else [0, 1, 3, 2]
    return U[:, np.argsort(order)] if p.d == 4 else U


def fit_clustered(args):
    import warnings
    warnings.filterwarnings("ignore")
    from surr import problems as P
    from surr.learners import make
    name, learner, n, seed, split = args
    p = P.get(name)
    U = clustered_pool(p, seed % 5)                                        # 5 pools, 2 splits each
    X = to_x(p, U); y, c = p(X), p.clean(X)
    rng = np.random.default_rng(seed)
    if split == "level":                                                   # hold out whole pressure-like levels
        lev = np.unique(U[:, 1]); hold = rng.choice(lev, int(round(0.2 * len(lev))), replace=False)
        te = np.flatnonzero(np.isin(U[:, 1], hold)); tr = rng.permutation(np.flatnonzero(~np.isin(U[:, 1], hold)))
    else:                                                                  # random 80/20 split of the runs
        perm = rng.permutation(len(U)); cut = int(0.8 * len(U))
        tr, te = perm[:cut], perm[cut:]
    if n < len(tr):
        tr = np.random.default_rng(1000 + seed).choice(tr, n, replace=False)
    try:
        lp = make(learner, seed=seed).fit(U[tr], np.log(y[tr])).predict(U[te])
        return dict(problem=name, learner=learner, n=n, seed=seed, split=split, observed=rel(lp, y[te]),
                    clean=rel(lp, c[te]))
    except Exception as e:
        return dict(problem=name, learner=learner, n=n, seed=seed, split=split, error=repr(e)[:120])


def artefacts():
    from sklearn.gaussian_process import GaussianProcessRegressor as G
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
    from surr import problems as P
    rows = {}
    for name in PROBS:
        p = P.get(name)
        U = design(p, 1024, 0); X = to_x(p, U)
        y, c = p(X), p.clean(X)
        r = np.log(y / c); ly = np.log(y)
        Us = U[:500]; z = (ly[:500] - ly[:500].mean()) / ly[:500].std()
        gp = G(C() * Matern([0.3] * p.d, nu=2.5) + WhiteKernel(1e-4), n_restarts_optimizer=2, random_state=0).fit(Us, z)
        rows[name] = {"jitter sd (log)": r.std(), "jitter share of var": r.var() / ly.var(),
                      "tied values": 1 - len(np.unique(y)) / len(y),
                      "GP nugget / jitter var": gp.kernel_.k2.noise_level / (r[:500].var() / ly[:500].var())}
    return pd.DataFrame(rows).T


def similarity():
    """Distance of each problem's training sets to R-FEA's, in the E10 feature space at matched density."""
    import e10_selector as E10
    import e11_similarity as SIM
    from surr import problems as P
    R = SIM.rfea_features()
    F = pd.read_csv(E10.FEAT)
    F["m"] = (F.n / F.d).round().astype(int)
    rows = []
    for n, m in SIM.MATCH.items():
        nn = 498 if n == "all" else n
        Sm = F[F.m == m]
        med = Sm[SIM.FEATS].median()
        iqr = (Sm[SIM.FEATS].quantile(0.75) - Sm[SIM.FEATS].quantile(0.25)).replace(0, 1.0)
        zr = ((R[R.n == n][SIM.FEATS] - med) / iqr).to_numpy()
        zs = ((Sm[SIM.FEATS] - med) / iqr).to_numpy()
        cell = Sm.assign(dist=np.sqrt(((zr[:, None, :] - zs[None]) ** 2).sum(-1)).mean(0))
        cdist = cell.groupby(["problem", "noise", "level"]).dist.mean().sort_values()
        row = {"n": n, "nearest E3 cell": " ".join(map(str, cdist.index[0])), "its distance": cdist.iloc[0]}
        for name in PROBS:
            p = P.get(name)
            fz = []
            for sd in range(3):
                U = design(p, nn, sd)
                f = E10.features_xy(U, np.log(p(to_x(p, U))))
                fz.append(((pd.Series(f)[SIM.FEATS] - med) / iqr).to_numpy(float))
            dist = np.mean([np.sqrt(((zr - z) ** 2).sum(-1)).mean() for z in fz])
            row[name] = dist
            row[name + " rank"] = int((cdist.values < dist).sum()) + 1
        rows.append(row)
    return pd.DataFrame(rows).set_index("n")


def main(workers):
    from e3_learners import md
    tasks = [(pn, L, n, s) for pn in PROBS for L in LEARNERS for n in NS for s in SEEDS]
    mtasks = [(m, kw, nh, s) for m, kw in MF for nh in NH for s in SEEDS]
    raw = ROOT / "results" / "raw" / "SIZING"
    raw.mkdir(parents=True, exist_ok=True)
    if (raw / "learners.csv").exists() and (raw / "mf.csv").exists():     # fits are deterministic: reuse
        D, Mf = pd.read_csv(raw / "learners.csv"), pd.read_csv(raw / "mf.csv")
    else:
        with ProcessPoolExecutor(workers) as ex:
            D = pd.DataFrame(list(ex.map(fit_one, tasks, chunksize=4)))
            D.to_csv(raw / "learners.csv", index=False)
            Mf = pd.DataFrame(list(ex.map(fit_mf, mtasks, chunksize=2)))
            Mf.to_csv(raw / "mf.csv", index=False)
    out = ["# Sizing test problems: do they reproduce R-FEA?\n",
           "Relative RMSE of y on 2000 test points, mean over 10 seeds; learners fit log y on Sobol' designs.\n",
           "## Solver artefacts (1024 Sobol' points; GP nugget from an ML Matérn-5/2 fit on 500 of them)\n",
           md(artefacts(), ".3g"), ""]
    if "error" in D:
        out.append(f"{D.error.notna().sum()} learner fits failed.\n")
        D = D[D.error.isna()]
    for target in ("observed", "clean"):
        T = D.groupby(["problem", "n", "learner"])[target].mean().unstack("learner")
        T["best"] = T.idxmin(axis=1)
        out += [f"## Learners, scored against the {target} output\n", md(T, ".3g"), ""]
    if "error" in Mf:
        out.append(f"{Mf.error.notna().sum()} MF fits failed.\n")
        Mf = Mf[Mf.error.isna()]
    G = Mf.groupby(["method", "nH"])["observed"].mean().unstack("nH")   # .observed is a GroupBy attribute
    out += ["## Multi-fidelity on sz_vessel (low fidelity: membrane formula, free; relative RMSE vs observed)\n",
            md(G, ".3g"), "", "Ratio to the HF-only GP:\n", md(G / G.loc["hf_only"], ".3g"), ""]
    cf = raw / "clustered.csv"
    if cf.exists():
        K = pd.read_csv(cf)
    else:
        ctasks = [(pn, L, n, s, sp) for pn in ("sz_vessel", "sz_vessel_campaign", "sz_panel")
                  for L in ("gp", "hetgp", "ens_press", "catboost", "extratrees") for n in (60, 500)
                  for s in SEEDS for sp in ("random", "level")]
        with ProcessPoolExecutor(workers) as ex:
            K = pd.DataFrame(list(ex.map(fit_clustered, ctasks, chunksize=4)))
        K.to_csv(cf, index=False)
    if "error" in K:
        K = K[K.error.isna()]
    KT = K.groupby(["problem", "n", "split", "learner"])["observed"].mean().unstack("learner")
    KT["best"] = KT.idxmin(axis=1)
    out += ["## R-FEA-like clustered design (89 % of runs on five planes, partial grids, shared levels); test runs "
            "drawn at random from the pool or as whole held-out levels of the second input\n", md(KT, ".3g"), ""]
    try:
        out += ["## Distance to R-FEA in the selector-feature space (rank among all E3 cells at that density)\n",
                md(similarity(), ".3g"), ""]
    except Exception as e:                                               # R-FEA data exist only on the study laptop
        out.append(f"(similarity skipped: {e})\n")
    (ROOT / "results" / "SIZING_report.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6)
    main(ap.parse_args().workers)
