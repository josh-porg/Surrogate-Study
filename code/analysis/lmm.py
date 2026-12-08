"""Linear mixed-effects models of the benchmark (docs/MATHEMATICS.md §9, "explaining variation"; STUDY D-27).

Unlike the factorial ANOVA (anova_decomp.py), the mixed model uses the unbalanced design and treats problems as a sample
from a population, so its variance components generalise to unseen problems:

    y = method × (log N + log d) + method:noise level + S + (1 | problem) + (1 | method:problem) + ε

The noise level is a function of the noise setting S, so its common effect is carried by S; only the method-specific
noise slopes relative to the reference method are identified.

y = log NRMSE (E3) or log regret (E9), averaged over seeds within each cell (E3) or per instance (E9); N = samples per
dimension; S = the noise setting (fixed). σ²_P is the spread of problem difficulty, σ²_MP the spread of method effects
across problems (the "no universal winner" component), σ²_ε the rest.
  M0  method main effects only (plus N, d, S)
  M1  + a slope per method in log N and log d, and a method-specific noise slope
The proportional reduction of σ²_MP from M0 to M1 is the share of method-by-problem variation those features explain.
Category, with 24 levels × 41 methods, is tested in a second stage: the M1 predicted method:problem effects (BLUPs) are
regressed per method on category dummies with leave-one-problem-out CV (the CV R² is the share of the remaining σ²_MP
that category explains for unseen problems).

    python code/analysis/lmm.py            (E3)
    python code/analysis/lmm.py E9
Writes results/LMM_<view>_report.md.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "code" / "analysis"))
from e3_learners import md  # noqa: E402

warnings.filterwarnings("ignore")


def data(view):
    import anova_decomp as A
    if view == "E3":
        df = A.load_e3()
        df = df[df.S.isin(["none:0.0", "additive:0.01", "additive:0.1"])]
        g = df.groupby(["method", "problem", "N", "S", "level", "cat", "d"]).y.mean().reset_index()
    else:
        df = A.load_e9()
        g = df.groupby(["method", "problem", "N", "S", "seed", "cat", "d"]).y.mean().reset_index()
        g["level"] = g.S.astype(float)
    g["logN"] = np.log(g.N) - np.log(g.N).mean()
    g["logd"] = np.log(g.d) - np.log(g.d).mean()
    g["lvl"] = g.level / 0.01                      # slopes per 1 % noise (E9 noise reaches 1 % only)
    g["mp"] = g.method + "|" + g.problem
    return g


def fit(g, formula, ref):
    import statsmodels.formula.api as smf
    m = smf.mixedlm(formula, g, groups=g["problem"], re_formula="1",
                    vc_formula={"mp": "0 + C(method, Treatment('%s'))" % ref})
    return m.fit(reml=True, method=["lbfgs"], maxiter=300)


def components(r):
    return dict(sigma2_problem=float(r.cov_re.iloc[0, 0]), sigma2_method_x_problem=float(r.vcomp[0]),
                sigma2_residual=float(r.scale))


def blups(r, g, ref):
    """Predicted method:problem effects from the fitted model (problem intercept removed)."""
    rows = []
    levels = sorted(g.method.unique())
    for prob, eff in r.random_effects.items():
        vals = eff.drop(eff.index[0]).values               # first entry: the problem intercept
        for mth, v in zip(levels, vals):
            rows.append(dict(problem=prob, method=mth, u=v))
    return pd.DataFrame(rows)


def category_stage(U, g):
    """LOPO CV R² of the method:problem BLUPs on category dummies, per method, pooled."""
    cat = g.groupby("problem").cat.first()
    U = U.assign(cat=U.problem.map(cat))
    num, den = 0.0, 0.0
    for mth, h in U.groupby("method"):
        pred = np.zeros(len(h))
        for i, p in enumerate(h.problem.values):
            tr = h[h.problem != p]
            mu = tr.groupby("cat").u.mean()
            pred[i] = mu.get(h.cat.values[i], tr.u.mean())
        num += ((h.u.values - pred) ** 2).sum(); den += (h.u.values ** 2).sum()
    return 1 - num / den


def main(view="E3"):
    g = data(view)
    ref = "gp" if "gp" in set(g.method) else sorted(g.method.unique())[0]
    tr = "C(method, Treatment('%s'))" % ref
    out = [f"# Linear mixed-effects model of {view} ({len(g)} cells, {g.method.nunique()} methods, "
           f"{g.problem.nunique()} problems)\n",
           "y = log NRMSE (E3) or log regret at 500d (E9); random intercepts for problem and for method within problem; "
           f"REML. Method effects are relative to `{ref}`.\n"]
    # explicit method-by-noise columns, so that patsy does not full-rank-code the method factor (collinear with C(S))
    nl = {m: f"nl{i}" for i, m in enumerate(m for m in sorted(g.method.unique()) if m != ref)}
    for m, c in nl.items():
        g[c] = (g.method == m) * g.lvl
    r0 = fit(g, f"y ~ {tr} + logN + logd + C(S)", ref)
    r1 = fit(g, f"y ~ {tr} * (logN + logd) + C(S) + " + " + ".join(nl.values()), ref)
    c0, c1 = components(r0), components(r1)
    T = pd.DataFrame({"M0 (method main effects)": c0, "M1 (+ method × log N, noise, log d)": c1})
    tot0 = sum(c0.values())
    T["M0 share"] = [v / tot0 for v in c0.values()]
    red = 1 - c1["sigma2_method_x_problem"] / c0["sigma2_method_x_problem"]
    U = blups(r1, g, ref)
    r2cat = category_stage(U, g)
    fixed_m = r0.fe_params[[k for k in r0.fe_params.index if k.startswith(tr)]]
    sd_fixed = float(np.std(np.r_[0.0, fixed_m.values]))
    out += ["## 1. Variance components\n", md(T, ".4g"), "",
            f"- Spread of method effects across problems: σ_MP = {np.sqrt(c0['sigma2_method_x_problem']):.3f} (log units), "
            f"against a spread of {sd_fixed:.3f} in the method main effects: the method-by-problem component is "
            f"{c0['sigma2_method_x_problem'] / sd_fixed ** 2:.2f}× the variance of the main effects.",
            f"- Method slopes in log N, noise level and log d explain {max(red, 0):.1%} of σ²_MP (raw {red:.1%}).",
            (f"- Problem category explains a further {r2cat:.1%} of the remaining method:problem effects for unseen "
             "problems (leave-one-problem-out CV on the M1 BLUPs)." if r2cat > 0 else
             f"- Problem category has no predictive value for the remaining method:problem effects of unseen problems "
             f"(leave-one-problem-out CV R² = {r2cat:.2f})."),
            f"- AIC is not defined under REML; log-likelihoods: M0 {r0.llf:.1f}, M1 {r1.llf:.1f}.\n"]
    fe = r0.fe_params[[k for k in r0.fe_params.index if k.startswith(tr)]]
    fe.index = [k.split("[T.", 1)[1][:-1] for k in fe.index]
    se = r0.bse[[k for k in r0.bse.index if k.startswith(tr)]].values
    F = pd.DataFrame({"effect vs " + ref: fe.values, "SE": se, "ratio": np.exp(fe.values)}, index=fe.index)
    out += [f"## 2. Method main effects (M0; ratio = geometric-mean error relative to {ref})\n",
            md(F.sort_values(F.columns[0]), ".3g"), ""]
    sl = {}
    for v in ("logN", "logd"):
        ks = [k for k in r1.fe_params.index if k.startswith(tr) and k.endswith(":" + v)]
        base = float(r1.fe_params[v])
        sl[v] = pd.Series({k.split("[T.", 1)[1].rsplit("]:", 1)[0]: base + float(r1.fe_params[k]) for k in ks} | {ref: base})
    sl["lvl"] = pd.Series({m: float(r1.fe_params[c]) for m, c in nl.items()} | {ref: 0.0})
    S = pd.DataFrame(sl).rename(columns={"logN": "slope per log N", "lvl": f"per 1 % noise, vs {ref}",
                                         "logd": "per log d"})
    out += ["## 3. Method slopes (M1): change in log error per unit (negative = improves); noise slopes are "
            f"relative to {ref}, the common noise effect being carried by the noise setting\n",
            md(S.sort_values("slope per log N"), ".3g"), ""]
    (ROOT / "results" / f"LMM_{view}_report.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else "E3")
