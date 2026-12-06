"""E9 analysis (RQ5/RQ6, H6/H7): optimizing on the surrogate. Interim-safe: uses whatever records exist.

Regret = (f(x̂) − f*) / std(f) on the true function at the incumbent after 10d … 500d surrogate evaluations.
Success = regret < 1e-2 (1 % of the function's spread). Unit of analysis for tests = problem.
1. Overall: success rate and geometric-mean regret (floored at 1e-8) per surrogate (best optimizer per surrogate,
   and averaged over optimizers), at the full budget; the "truth" row is the optimizer-only baseline.
2. H6 — does accuracy predict optimization? Per (problem, instance, n, noise, optimizer): Spearman correlation
   between the surrogates' NRMSE ranking and their regret ranking; distribution per optimizer class.
3. Gradient source: surrogate's own gradient vs finite differences inside the budget, paired, per gradient method
   and per surrogate.
4. The design-only baseline: share of tasks where optimizing the surrogate beats simply taking the best training
   point (no optimizer).
5. Anytime: success rate vs evaluations for the truth and the three best surrogates.
6. Interaction: best surrogate × optimizer pair per problem; how many distinct pairs win.

    python code/analysis/e9_analysis.py [E9 | E9x | all]
E9 (default; merges the E9_ipopt re-runs) writes results/E9_report.md; E9x writes E9x_report.md; all (171 problems,
E9 restricted to E9x's design: instances 0-4, noise-free) writes E9all_report.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))
from e3_learners import cfg_name, md  # noqa: E402

LOCAL_GRAD = {"slsqp", "lbfgsb", "trust_constr", "ipopt_multistart", "basin_hopping"}
FIRST_ORDER = {"adam", "sgd_momentum", "bb_gd", "robbins_monro", "kiefer_wolfowitz", "spsa"}
LOCAL_DFO = {"nelder_mead", "cobyla"}
GLOBAL = {"direct", "differential_evolution", "cmaes", "pso"}
FLOOR, OK = 1e-8, 1e-2


def opt_class(o):
    o = o.split("|")[0]
    return ("local gradient" if o in LOCAL_GRAD else "first-order SA" if o in FIRST_ORDER else
            "local derivative-free" if o in LOCAL_DFO else "global")


VIEWS = {  # name -> (record folders, report file, filter on the task table)
    "E9": (("E9_optim", "E9_ipopt"), "E9_report.md", None),
    "E9x": (("E9x_optim",), "E9x_report.md", None),
    # all 171 problems on E9x's reduced design: E9 restricted to instances 0-4, noise-free
    "all": (("E9_optim", "E9_ipopt", "E9x_optim"), "E9all_report.md", lambda t: (t.inst < 5) & (t.noise == 0)),
    # the full design on the 133 new problems (E9x + its complement E9xf), and all 171 problems on E9's full design
    "E9xfull": (("E9x_optim", "E9xf_optim"), "E9xfull_report.md", None),
    "allfull": (("E9_optim", "E9_ipopt", "E9x_optim", "E9xf_optim"), "E9allfull_report.md", None),
}


def load(exps=("E9_optim", "E9_ipopt")):
    """Rows per (task, optimizer, checkpoint). E9_ipopt records re-run only IPOPT on an E9 task (same fit, same seeds),
    so they contribute their IPOPT runs and no task row; E9's own IPOPT runs on those tasks are errors (no regret)
    and are skipped."""
    rows, tasks, seen = [], [], set()
    for exp in exps:
        for f in sorted((ROOT / "results" / "raw" / exp).glob("*.jsonl")):
            _read(f, exp, rows, tasks, seen)
    return pd.DataFrame(rows), pd.DataFrame(tasks)


def _read(f, exp, rows, tasks, seen):
    for line in f.read_text(encoding="utf8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r["key"] in seen or r.get("status") != "ok":
            seen.add(r["key"]); continue
        seen.add(r["key"])
        c = r["cfg"]
        surr = "truth" if c["learner"] == "truth" else cfg_name(c)
        t = dict(problem=c["problem"], inst=c["shift_seed"], n=c.get("n", 0), noise=c.get("level", 0.0), surr=surr,
                 nrmse=r.get("nrmse", 0.0), design_best=r.get("design_best_regret", np.nan),
                 confirmed=r.get("fstar_confirmed", True), exp=exp)
        if exp != "E9_ipopt":
            tasks.append(t)
        for opt, v in r["runs"].items():
            if "regret" not in v:
                continue
            for k, (reg, dist) in enumerate(zip(v["regret"], v["dist"])):
                rows.append({**t, "opt": opt, "cp": r["checkpoints"][k], "regret": max(reg, FLOOR), "dist": dist,
                             "nfev": v.get("nfev", np.nan), "wall": v.get("wall", np.nan)})


def load_e9b():
    rows, seen = [], set()
    for f in sorted((ROOT / "results" / "raw" / "E9b_managed").glob("*.jsonl")):
        for line in f.read_text(encoding="utf8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["key"] in seen or r.get("status") != "ok" or not r.get("fstar_confirmed", True):
                seen.add(r["key"]); continue
            seen.add(r["key"]); c = r["cfg"]
            for k, reg in zip(r["checkpoints"], r["regret"]):
                rows.append(dict(problem=c["problem"], inst=c["shift_seed"], noise=c["level"], method=c["method"],
                                 true_evals=k, regret=max(reg, FLOOR)))
    return pd.DataFrame(rows)


def crossover(df, T):
    """H7 at matched TRUE-evaluation cost (×d): managed loops (E9b), fit once then optimize the surrogate (E9: cost =
    design size n; the best fixed optimizer per surrogate, scored at 500d surrogate evaluations), optimizers run on
    the true function (E9 truth rows at 10d/20d/50d), and the model-free baselines."""
    B = load_e9b()
    if B.empty:
        return ["## 7. H7 cost crossover: no E9b records yet\n"]
    rows = []
    for (m, k), g in B.groupby(["method", "true_evals"]):
        rows.append(dict(approach=f"managed: {m}" if m not in ("random", "sobol") else f"baseline: {m}", cost=k,
                         success=(g.regret < OK).mean(), geo_regret=np.exp(np.log(g.regret).mean())))
    # on the true function an exact gradient would be free ("|model"); real problems rarely offer one, so the
    # truth row uses the best derivative-free or finite-difference optimizer (2026-11-15)
    tr = df[(df.surr == "truth") & df.cp.isin([10, 20, 50]) & ~df.opt.str.endswith("|model")]
    if len(tr):
        best = tr.assign(lr=np.log(tr.regret)).groupby("opt").lr.mean().idxmin()
        for k, g in tr[tr.opt == best].groupby("cp"):
            rows.append(dict(approach=f"optimizer on f: {best}", cost=k, success=(g.regret < OK).mean(),
                             geo_regret=np.exp(np.log(g.regret).mean())))
    full = df[(df.cp == df.cp.max()) & (df.surr != "truth")]
    if len(full):
        d_of = full.groupby("problem").n.min() / 10                       # E9 designs are n = 10d and 50d
        full = full.assign(cost=(full.n / full.problem.map(d_of)).round().astype(int))
        fo = full.assign(lr=np.log(full.regret)).groupby(["surr", "opt", "cost"]).lr.mean().reset_index()
        for (s, k), g in fo.groupby(["surr", "cost"]):
            opt = g.sort_values("lr").opt.iloc[0]
            sel = full[(full.surr == s) & (full.opt == opt) & (full.cost == k)]
            rows.append(dict(approach=f"fit once: {s} + {opt}", cost=k, success=(sel.regret < OK).mean(),
                             geo_regret=np.exp(np.log(sel.regret).mean())))
    R = pd.DataFrame(rows).pivot_table(index="approach", columns="cost", values="success")
    G = pd.DataFrame(rows).pivot_table(index="approach", columns="cost", values="geo_regret")
    return ["## 7. H7: success rate at matched true-evaluation cost (columns: true evaluations ÷ d)\n",
            "Fit-once rows use the best fixed optimizer per surrogate (chosen on all problems: optimistic).\n",
            md(R.sort_values(R.columns[-1], ascending=False).head(25), ".2f"), "",
            "Geometric-mean regret:\n", md(G.loc[R.sort_values(R.columns[-1], ascending=False).head(25).index], ".3g"),
            ""]


def cost_section(df):
    """Optimizers at matched cost. Every run is scored at the incumbent when the evaluation counter reaches each
    checkpoint, so running past the 500·d cap (IPOPT, trust-constr, DIRECT, CMA-ES overshoot; scipy/casadi expose
    iteration limits only) cannot improve a score; stopping early keeps the final incumbent. Gradients of the
    "model" arm are not counted (one call each), so its evaluation counts understate its cost."""
    from surr.problems import get
    full = df[df.cp == df.cp.max()].copy()
    dmap = {p: get(p).d for p in full.problem.unique()}
    full["used"] = full.nfev / (full.cp * full.problem.map(dmap))
    out = ["## 8. Cost: optimizers at matched evaluation budgets\n",
           "Success at 10d / 50d / 500d evaluations (scored when the counter reaches the checkpoint, so overshooting "
           "the cap gives no advantage); budget used = evaluations ÷ (500·d), median and share of runs past the cap; "
           "wall = median seconds per run. Model-gradient calls are free here (not counted).\n"]
    for lab, sel in (("on the surrogates", df.surr != "truth"), ("on the true function", df.surr == "truth")):
        g = df[sel]
        S = g.assign(ok=g.regret < OK).pivot_table(index="opt", columns="cp", values="ok", aggfunc="mean")
        S = S[[c for c in (10, 50, 500) if c in S.columns]].add_prefix("success_")
        if S.empty or S.shape[1] == 0:                        # interim runs: a group with no rows yet
            out += [f"### {lab}: no records yet\n"]; continue
        f2 = full[sel[full.index]]
        C = f2.groupby("opt").agg(used_median=("used", "median"), past_cap=("used", lambda x: (x > 1.0001).mean()),
                                  wall_s=("wall", "median"))
        R = S.join(C)
        for c in S.columns:
            R[f"rank_{c.split('_')[1]}"] = R[c].rank(ascending=False, method="min").astype(int)
        out += [f"### {lab}\n", md(R.sort_values(S.columns[-1], ascending=False), ".3g"), ""]
    return out


def main(view="E9"):
    exps, report, keep = VIEWS[view]
    df, T = load(exps)
    if df.empty:
        print(f"no {view} records yet"); return
    if keep is not None:
        T = T[keep(T)]; df = df[keep(df)]
    df = df[df.confirmed]
    full = df[df.cp == df.cp.max()]
    out = [f"# {view} — optimization on the surrogate ({len(T)} tasks, {df.problem.nunique()} problems; "
           f"records: {', '.join(exps)})\n",
           f"Regret normalised by std(f); success = regret < {OK:g}. Instances with an unconfirmed f* are excluded.\n"]

    # 1. per surrogate
    s1 = full.assign(succ=full.regret < OK, lr=np.log(full.regret)).groupby(["surr", "opt"]).agg(
        success=("succ", "mean"), lr=("lr", "mean")).reset_index()
    best = s1.sort_values("success", ascending=False).groupby("surr").head(1).set_index("surr")
    avg = s1.groupby("surr").agg(success_avg=("success", "mean"), geo_regret_avg=("lr", lambda x: np.exp(x.mean())))
    tab = avg.join(best[["opt", "success"]].rename(columns={"opt": "best optimizer", "success": "success_best"}))
    nr = T.groupby("surr").nrmse.median()
    tab["median NRMSE"] = nr
    out += ["## 1. Surrogates at the full budget (500d)\n", md(tab.sort_values("success_best", ascending=False), ".3g"), ""]

    # 2. H6
    sub = full[full.surr != "truth"]
    cors = []
    for key, grp in sub.groupby(["problem", "inst", "n", "noise", "opt"]):
        if grp.surr.nunique() >= 5 and grp.nrmse.nunique() > 1 and grp.regret.nunique() > 1:
            cors.append(dict(opt=key[-1], cls=opt_class(key[-1]),
                             rho=stats.spearmanr(grp.nrmse, grp.regret).statistic))
    C = pd.DataFrame(cors)
    if len(C):
        h6 = C.groupby("cls").rho.describe()[["count", "mean", "25%", "50%", "75%"]]
        out += ["## 2. H6: does surrogate accuracy predict optimization regret? (Spearman ρ of NRMSE vs regret "
                "rankings across surrogates, per problem × instance × n × noise × optimizer)\n", md(h6, ".2f"),
                f"\nOverall median ρ = {C.rho.median():.2f}; share of settings with ρ > 0.5: {(C.rho > 0.5).mean():.0%}.\n"]

    # 3. gradient source
    gr = full[full.opt.str.endswith(("|fd", "|model"))].copy()
    if len(gr):
        gr["method"] = gr.opt.str.split("|").str[0]; gr["src"] = gr.opt.str.split("|").str[1]
        pv = gr.pivot_table(index=["problem", "inst", "n", "noise", "surr", "method"], columns="src", values="regret")
        pv = pv.dropna()
        lr = np.log(pv["model"] / pv["fd"])
        t3 = pd.DataFrame({"model / fd regret (geo)": np.exp(lr.groupby(level="method").mean()),
                           "model better (share)": (lr < 0).groupby(level="method").mean(),
                           "pairs": lr.groupby(level="method").size()})
        out += ["## 3. Surrogate gradient vs finite differences (< 1: the surrogate's gradient gives lower regret)\n",
                md(t3, ".2f"), "",
                "By surrogate:\n", md(pd.DataFrame({"model / fd (geo)": np.exp(lr.groupby(level="surr").mean())}), ".2f"), ""]

    # 4. design-only baseline
    bestopt = full[full.surr != "truth"].groupby(["problem", "inst", "n", "noise", "surr"]).regret.min()
    db = T[T.surr != "truth"].set_index(["problem", "inst", "n", "noise", "surr"]).design_best.reindex(bestopt.index)
    out += [f"## 4. Optimizing the surrogate vs taking the best training point\n",
            f"Best optimizer on the surrogate beats the best training point in {(bestopt < db).mean():.0%} of tasks; "
            f"geometric-mean regret {np.exp(np.log(bestopt).mean()):.3g} vs {np.exp(np.log(np.maximum(db, FLOOR)).mean()):.3g}.\n"]

    # 5. anytime
    top = tab.drop(index="truth", errors="ignore").sort_values("success_best", ascending=False).index[:3].tolist()
    any_ = df[df.surr.isin(["truth"] + top)].assign(succ=lambda x: x.regret < OK).groupby(["surr", "cp"]).succ.mean().unstack("cp")
    out += ["## 5. Success rate vs evaluations (×d), averaged over optimizers\n", md(any_, ".2f"), ""]

    # 6. winning pairs per problem
    pr = full[full.surr != "truth"].assign(lr=lambda x: np.log(x.regret)).groupby(["problem", "surr", "opt"]).lr.mean()
    wins = pr.groupby(level="problem").idxmin().apply(lambda t: f"{t[1]} + {t[2]}")
    out += [f"## 6. Best surrogate + optimizer per problem ({wins.nunique()} distinct pairs over {len(wins)} problems)\n",
            md(wins.to_frame("best pair (geo-mean regret)"), ""), ""]
    out += cost_section(df)
    out += crossover(df, T)
    (ROOT / "results" / report).write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")         # reports use Greek letters; the Windows console is cp1252
    main(sys.argv[1] if len(sys.argv) > 1 else "E9")
