"""Variance decomposition of the benchmark: how much of the variation in performance is due to the method, the problem,
the data, and their interactions, and how much of the method-dependent part is predictable from problem features.
This is the "explaining variation" analysis of docs/MATHEMATICS.md §9 (PLAN 2.8), done as ANOVA and fANOVA.

1. Classical ANOVA on a balanced block: response = log error averaged over seeds in each cell; factors method (M),
   problem (P), samples per dimension (N), noise setting (S). All 2^4 − 1 effects by the Möbius (inclusion–exclusion)
   decomposition of the full factorial table, which is orthogonal because the block is complete. The seed-to-seed
   variance is the replication residual. "No universal winner" reads as SS(M×P) > SS(M).
2. Predictability: the method-dependent part R = y − mean over methods (= M + every interaction with M) predicted
   from (method, problem features, N, S) by gradient boosting, with leave-problem-out and leave-category-out
   cross-validation. The CV R² is the share of method-dependent variance a selector could predict for an unseen
   problem.
3. fANOVA (Hutter, Hoos & Leyton-Brown 2014): a boosted model of y on (method, category, d, N, S) evaluated on the full
   product grid of those factors and decomposed in the same way; uniform marginalisation over the grid.

Problem features here are the registry's category and dimension only. The ELA features (E10) will replace them when
computed.

    python code/analysis/anova_decomp.py           (E3)
    python code/analysis/anova_decomp.py E9        (E9: log regret at the full budget, best fixed optimizer per surrogate)
Writes results/ANOVA_<view>_report.md.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "code" / "analysis"))
from e3_learners import md  # noqa: E402

FL = 1e-8


def mobius(Y, names):
    """All factorial effects of a complete array Y (one axis per factor): SS per subset of factors."""
    k = Y.ndim
    out = {}
    mean_over = {}
    for keep in itertools.chain.from_iterable(itertools.combinations(range(k), r) for r in range(k + 1)):
        drop = tuple(a for a in range(k) if a not in keep)
        mean_over[keep] = Y.mean(axis=drop, keepdims=True) if drop else Y
    for r in range(1, k + 1):
        for A in itertools.combinations(range(k), r):
            eff = np.zeros_like(mean_over[A])
            for s in range(len(A) + 1):
                for B in itertools.combinations(A, s):
                    eff = eff + (-1) ** (len(A) - len(B)) * np.broadcast_to(mean_over[B], mean_over[A].shape)
            out["×".join(names[a] for a in A)] = float((np.broadcast_to(eff, Y.shape) ** 2).sum())
    return out


def balanced_block(df, factors, y, min_cover=0.97):
    """Cell means on the largest complete block: drop methods (first factor) that cover < min_cover of the cells,
    then cells missing any remaining method."""
    M, rest = factors[0], factors[1:]
    g = df.groupby(factors)[y].agg(["mean", "var", "count"]).reset_index()
    cells = g[rest].drop_duplicates()
    cov = g.groupby(M).size() / len(cells)
    keep_m = cov[cov >= min_cover].index
    g = g[g[M].isin(keep_m)]
    full = g.groupby(rest)[M].nunique()
    good = full[full == len(keep_m)].index
    g = g.set_index(rest).loc[good].reset_index()
    # the remaining cells must form a full product over the other factors: greedily drop the level (of any factor)
    # with the most missing cells until the table is complete
    while True:
        levels = [sorted(g[f].unique(), key=str) for f in factors]
        need = np.prod([len(l) for l in levels])
        if len(g) == need:
            break
        worst, wf = None, None
        for f, lv in zip(factors, levels):
            per = g.groupby(f).size()
            exp = need / len(lv)
            miss = (exp - per).max(); lvl = (exp - per).idxmax()
            frac = miss / exp
            if worst is None or frac > worst[0]:
                worst, wf = (frac, lvl), f
        g = g[g[wf] != worst[1]]
    idx = pd.MultiIndex.from_product(levels, names=factors)
    G = g.set_index(factors).reindex(idx)
    Y = G["mean"].to_numpy().reshape([len(l) for l in levels])
    within = float((G["var"].fillna(0) * (G["count"] - 1)).sum())      # replication (seed) SS
    return Y, levels, within, int(G["count"].sum())


def classical(df, factors, names, y):
    Y, levels, within, nobs = balanced_block(df, factors, y)
    if np.isnan(Y).any():
        raise ValueError("block not complete")
    reps = nobs / Y.size
    ss = {k: v * reps for k, v in mobius(Y, names).items()}             # cell-mean SS × replicates per cell
    ss["seed (replication)"] = within
    tot = sum(ss.values())
    T = pd.DataFrame({"SS share": {k: v / tot for k, v in ss.items()}}).sort_values("SS share", ascending=False)
    info = dict(zip(names, [len(l) for l in levels]))
    return T, info, Y, levels


def predictability(df, factors, feats, y, model_kw=None):
    """CV R² of the method-dependent part R = y − mean over methods in its cell, from (method, features, N, S)."""
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    M, P = factors[0], factors[1]
    cell = [f for f in factors if f != M]
    g = df.groupby(factors + feats)[y].mean().reset_index()
    g["R"] = g[y] - g.groupby(cell)[y].transform("mean")
    X = g[[M] + feats + [f for f in factors[2:]]].copy()
    for c in X.columns:
        if X[c].dtype == object:
            X[c] = X[c].astype("category")
    res = {}
    for label, groups in (("leave-problem-out", g[P]), ("leave-category-out", g["cat"] if "cat" in g else g[P])):
        pred = np.zeros(len(g))
        for tr, te in GroupKFold(n_splits=min(10, groups.nunique())).split(X, g["R"], groups):
            mdl = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                    verbose=-1, **(model_kw or {}))
            mdl.fit(X.iloc[tr], g["R"].iloc[tr])
            pred[te] = mdl.predict(X.iloc[te])
        r = g["R"].to_numpy()
        res[label] = dict(cv_R2=float(1 - np.mean((r - pred) ** 2) / np.mean(r ** 2)),
                          method_main_share=float(g.groupby(M)["R"].transform("mean").pow(2).sum() / (r ** 2).sum()))
    return pd.DataFrame(res).T, g


def fanova(df, factors_model, y):
    """Hutter et al. (2014): fit y on the factors, predict on the full product grid, decompose (uniform marginals)."""
    import lightgbm as lgb
    g = df.groupby(factors_model)[y].mean().reset_index()
    X = g[factors_model].copy()
    cats = {}
    for c in X.columns:
        if X[c].dtype == object:
            X[c] = X[c].astype("category"); cats[c] = X[c].cat.categories
    mdl = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, verbose=-1).fit(X, g[y])
    levels = [list(cats[c]) if c in cats else sorted(g[c].unique()) for c in factors_model]
    grid = pd.DataFrame(list(itertools.product(*levels)), columns=factors_model)
    for c in cats:
        grid[c] = pd.Categorical(grid[c], categories=cats[c])
    Yg = mdl.predict(grid).reshape([len(l) for l in levels])
    ss = mobius(Yg, factors_model)
    tot = sum(ss.values())
    return pd.DataFrame({"variance share": {k: v / tot for k, v in ss.items()}}).sort_values("variance share",
                                                                                             ascending=False)


def load_e3():
    from e3_learners import load
    E, _ = load()
    E = E[E.src == "E3"].copy()
    E["y"] = np.log(E.nrmse + FL)
    E["S"] = E.noise + ":" + E.level.astype(str)
    return E.rename(columns={"cfg": "method", "m": "N"})


def load_e9():
    from e9_analysis import load
    df, _ = load(("E9_optim", "E9_ipopt"))
    df = df[(df.cp == df.cp.max()) & (df.surr != "truth") & df.confirmed]
    best = df.assign(lr=np.log(df.regret)).groupby(["surr", "opt"]).lr.mean().reset_index()
    best = best.loc[best.groupby("surr").lr.idxmin()][["surr", "opt"]]     # one fixed optimizer per surrogate
    df = df.merge(best, on=["surr", "opt"])
    from surr.problems import REGISTRY
    df["cat"] = df.problem.map(lambda p: REGISTRY[p].category)
    df["d"] = df.problem.map(lambda p: REGISTRY[p].d)
    df["N"] = (df.n / df.d).round().astype(int)
    df["S"] = df.noise.astype(str)
    df["y"] = np.log(np.maximum(df.regret, 1e-8))
    return df.rename(columns={"surr": "method", "inst": "seed"})


def main(view="E3"):
    df = load_e3() if view == "E3" else load_e9()
    resp = "log NRMSE" if view == "E3" else "log regret at 500d (best fixed optimizer per surrogate)"
    factors, names = ["method", "problem", "N", "S"], ["M", "P", "N", "S"]
    out = [f"# Variance decomposition of {view} ({resp})\n",
           "M = method, P = problem, N = samples per dimension, S = noise setting. Shares of the total sum of squares.\n"]
    full_df = df
    if view == "E3":
        # every E3 problem has N ∈ {5, 10, 20, 50, 100} and S ∈ {none, additive 1 %, additive 10 %}; the top N depends
        # on d (n ≤ 1000) and the other noise types ran on 21 problems only (reported as a second block below)
        df = df[df.N.isin([5, 10, 20, 50, 100]) & df.S.isin(["none:0.0", "additive:0.01", "additive:0.1"])]
    T, info, Y, levels = classical(df, factors, names, "y")
    mshare = T.loc["M", "SS share"]; mp = T.loc["M×P", "SS share"]
    mint = T.loc[[i for i in T.index if "M" in i.split("×") and i != "M"], "SS share"].sum()
    out += [f"## 1. Classical ANOVA on the balanced block ({info})\n", md(T, ".4f"), "",
            f"Method main effect {mshare:.3f}; method × problem {mp:.3f}; all method interactions {mint:.3f} "
            f"(ratio interactions / main = {mint / mshare:.2f}). "
            + ("The method × problem interaction exceeds the method main effect: no universal winner.\n" if mp > mshare
               else "The method main effect exceeds the method × problem interaction.\n")]
    if view == "E3":                                   # the noise-type block: 21 problems × all 11 noise settings
        nt = full_df[full_df.N.isin([5, 10, 20, 50, 100])]
        nt = nt[nt.problem.isin(nt.groupby("problem").S.nunique().loc[lambda s: s == 11].index)]
        try:
            T2, info2, _, _ = classical(nt, factors, names, "y")
            out += [f"### Noise-type block ({info2})\n", md(T2, ".4f"), ""]
        except ValueError as ex:
            out += [f"### Noise-type block: {ex}\n"]
    feats = ["cat", "d"]
    sub = df[df.method.isin(levels[0]) & df.problem.isin(levels[1])]
    P_, g = predictability(sub, factors, feats, "y")
    out += ["## 2. Is the method-dependent part predictable from problem features? (gradient boosting on method, "
            "category, d, N, S; cross-validated so test problems / categories are unseen)\n", md(P_, ".3f"), "",
            "cv_R2: share of the method-dependent variance (method main effect + all method interactions) predicted "
            "for unseen problems; method_main_share: the part a single best method would capture.\n"]
    F = fanova(sub.groupby(["method", "cat", "d", "N", "S"]).y.mean().reset_index(), ["method", "cat", "d", "N", "S"],
               "y")
    out += ["## 3. fANOVA of a boosted performance model over method × category × d × N × S (uniform grid)\n",
            md(F.head(15), ".4f"), ""]
    (ROOT / "results" / f"ANOVA_{view}_report.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else "E3")
