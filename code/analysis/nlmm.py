"""Nonlinear counterparts of the linear mixed model (lmm.py; STUDY D-28).

Two questions, on the same cell means as lmm.py:

1. spline — does the method-by-problem variance σ²_MP shrink further when the method-specific trends are nonlinear?
   M2: y ~ method × (B(log N) + B(log d) + C(S)) + (1 | problem) + (1 | method:problem), REML,
   with B a B-spline (df = 4 in log N, 3 in log d; linear where the factor has three or fewer values).
   The share of σ²_MP removed, against M0 from lmm.py, compares directly with M1's linear slopes.

2. ladder — how much of the method-dependent part R = y − (mean over methods in its cell) is predictable for unseen
   problems (and categories), model by model, on identical GroupKFold folds:
     best single method · linear (method × (log N, log d, S)) · spline (as M2) · spline + method × category ·
     LightGBM (as anova_decomp.predictability) · GPBoost (the same trees plus random intercepts for problem and
     method:problem, fitted on y; for unseen problems the random effects are zero).
   Predictions are centred within each cell, like the target. GPBoost is also fitted once to all data: its
   random-effect variances are the tree-model counterpart of σ²_MP, with and without category among the features.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "code" / "analysis"))
from e3_learners import md  # noqa: E402
import lmm  # noqa: E402

warnings.filterwarnings("ignore")
RIDGE = 1.0          # penalty on the summed squares; negligible for columns supported by hundreds of cells
BOOST = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20)


def cell_cols(g):
    return ["problem", "N", "S"] + (["seed"] if "seed" in g else [])


def term(g, v, df):
    return f"bs({v}, df={df})" if g[v].nunique() > 3 else v


def spline_terms(g):
    return term(g, "logN", 4), term(g, "logd", 3)


# ---------------------------------------------------------------------------------------------------- 1. spline
def spline(view):
    g = lmm.data(view)
    ref = "gp" if "gp" in set(g.method) else sorted(g.method.unique())[0]
    tr = "C(method, Treatment('%s'))" % ref
    bN, bd = spline_terms(g)
    t0 = time.time()
    r0 = lmm.fit(g, f"y ~ {tr} + logN + logd + C(S)", ref)
    r2 = lmm.fit(g, f"y ~ {tr} * ({bN} + {bd} + C(S))", ref)
    c0, c2 = lmm.components(r0), lmm.components(r2)
    red = 1 - c2["sigma2_method_x_problem"] / c0["sigma2_method_x_problem"]
    r2cat = lmm.category_stage(lmm.blups(r2, g, ref), g)
    T = pd.DataFrame({"M0 (method main effects)": c0, f"M2 (+ method × ({bN}, {bd}, S))": c2})
    out = [f"# Spline mixed model of {view} ({len(g)} cells, {g.method.nunique()} methods, "
           f"{g.problem.nunique()} problems)\n",
           "Random intercepts for problem and method within problem; REML. Compare with M1 (linear slopes) in "
           f"LMM_{view}_report.md.\n", md(T, ".4g"), "",
           f"- Nonlinear method trends explain {max(red, 0):.1%} of σ²_MP (raw {red:.1%}).",
           (f"- Problem category explains a further {r2cat:.1%} of the remaining method:problem effects for unseen "
            "problems (leave-one-problem-out CV on the M2 BLUPs)." if r2cat > 0 else
            f"- Problem category has no predictive value for the remaining method:problem effects of unseen problems "
            f"(LOPO CV R² = {r2cat:.2f})."),
           f"- Log-likelihoods (REML): M0 {r0.llf:.1f}, M2 {r2.llf:.1f}; {r2.fe_params.size} fixed effects; "
           f"{time.time() - t0:.0f} s.\n"]
    (ROOT / "results" / f"LMMS_{view}_report.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


# ---------------------------------------------------------------------------------------------------- 2. ladder
def _design(g, formula):
    import patsy
    return np.asarray(patsy.dmatrix(formula, g, return_type="matrix"))


def _centre(g, pred):
    return pred - pd.Series(pred, index=g.index).groupby([g[c] for c in cell_cols(g)]).transform("mean").to_numpy()


def _features(g, with_cat):
    X = g[["method", "logN", "lvl", "logd", "S"] + (["cat"] if with_cat else [])].copy()
    for c in ("method", "S", "cat"):
        if c in X:
            X[c] = X[c].astype("category")
    return X


def _gpboost(g, X, tr, te=None):
    import gpboost as gpb
    grp = np.c_[g.problem.to_numpy(), (g.method + "|" + g.problem).to_numpy()]
    gp = gpb.GPModel(group_data=grp[tr], likelihood="gaussian")
    ds = gpb.Dataset(X.iloc[tr], g.y.to_numpy()[tr])
    params = dict(learning_rate=BOOST["learning_rate"], num_leaves=BOOST["num_leaves"],
                  min_data_in_leaf=BOOST["min_child_samples"], verbose=-1)
    bst = gpb.train(params=params, train_set=ds, gp_model=gp, num_boost_round=BOOST["n_estimators"])
    if te is None:
        return bst, gp
    p = bst.predict(data=X.iloc[te], ignore_gp_model=True, pred_latent=True)   # random effects zero: unseen problem
    return np.asarray(p["fixed_effect"] if isinstance(p, dict) else p, float)


def ladder(view):
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    g = lmm.data(view).reset_index(drop=True)
    g["R"] = g.y - g.groupby(cell_cols(g)).y.transform("mean")
    r = g.R.to_numpy()
    bN, bd = spline_terms(g)
    lin = "0 + C(method) + C(method):(logN + logd + C(S))"
    spl = f"0 + C(method) + C(method):({bN} + {bd} + C(S))"
    designs = {"best single method": _design(g, "0 + C(method)"), "linear trends": _design(g, lin),
               "spline trends": _design(g, spl), "spline trends + method × category": _design(g, spl + " + C(method):C(cat)")}
    rows, t0 = {}, time.time()
    for label, groups in (("unseen problems", g.problem), ("unseen categories", g.cat)):
        folds = list(GroupKFold(n_splits=min(10, groups.nunique())).split(g, r, groups))
        preds = {k: np.zeros(len(g)) for k in list(designs) + ["LightGBM", "LightGBM + category",
                                                                "GPBoost", "GPBoost + category"]}
        for tr, te in folds:
            for k, A in designs.items():
                # light ridge: category dummies are collinear with the dimension terms (d is constant per problem),
                # which min-norm least squares extrapolates without bound on a held-out problem
                At = A[tr]
                beta = np.linalg.solve(At.T @ At + RIDGE * np.eye(A.shape[1]), At.T @ r[tr])
                preds[k][te] = A[te] @ beta
            for wc in (False, True):
                X = _features(g, wc)
                sfx = " + category" if wc else ""
                m = lgb.LGBMRegressor(verbose=-1, **BOOST).fit(X.iloc[tr], r[tr])
                preds["LightGBM" + sfx][te] = m.predict(X.iloc[te])
                preds["GPBoost" + sfx][te] = _gpboost(g, X, tr, te)
            print(f"  {view} {label}: fold done, {time.time() - t0:.0f} s", flush=True)
        rows[label] = {k: 1 - np.mean((r - _centre(g, p)) ** 2) / np.mean(r ** 2) for k, p in preds.items()}
    L = pd.DataFrame(rows)
    # tree-model counterpart of σ²_MP (all data)
    ref = "gp" if "gp" in set(g.method) else sorted(g.method.unique())[0]
    s0 = lmm.components(lmm.fit(g, "y ~ C(method, Treatment('%s')) + logN + logd + C(S)" % ref, ref))
    V = {"LMM M0 (method main effects)": s0}
    for wc in (False, True):
        _, gp = _gpboost(g, _features(g, wc), np.arange(len(g)))
        cp = gp.get_cov_pars()
        cp = cp.iloc[0] if hasattr(cp, "iloc") else cp
        vals = np.asarray(cp, float).ravel()
        V["GPBoost" + (" + category" if wc else "")] = dict(sigma2_problem=vals[1], sigma2_method_x_problem=vals[2],
                                                            sigma2_residual=vals[0])
    V = pd.DataFrame(V)
    share = 1 - V.loc["sigma2_method_x_problem"] / s0["sigma2_method_x_problem"]
    out = [f"# Predictability ladder of {view} ({len(g)} cells)\n",
           "Target: the method-dependent part R (log error minus its cell mean over methods). CV R² on identical "
           "GroupKFold folds; predictions centred within cells. Boosting: "
           + ", ".join(f"{k}={v}" for k, v in BOOST.items()) + ".\n",
           md(L, ".3f"), "",
           "## Random-effect variances: linear main effects against trees with random effects (all data)\n",
           md(V, ".4g"), "",
           "Share of the M0 method-by-problem variance removed by the tree fixed part: "
           + ", ".join(f"{k} {v:.1%}" for k, v in share.items() if k != "LMM M0 (method main effects)") + ".",
           f"\n{time.time() - t0:.0f} s.\n"]
    (ROOT / "results" / f"LADDER_{view}_report.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    part, view = sys.argv[1], sys.argv[2]
    {"spline": spline, "ladder": ladder}[part](view)
