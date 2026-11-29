"""E7 analysis (H8): do change-of-basis and co-learning methods win where the surface is simple in their basis, and do
learned encoders pay at large n? (STUDY D-24; the plan's E7, never run before.)

Synthetic arm (E7_large): 12 problems × n ∈ {1e3, 3e3, 1e4, 3e4} × noise. Data arm (E7_data): OpenML-CTR23 datasets
× n_train. Unit for tests = problem / dataset.
1. Per n: mean rank and geometric-mean ratio to the per-cell best, per learner (feasible fits only), with the share of
   cells where the learner was feasible.
2. H8: the F10 methods on the problems built for their basis (fourier_sparse for CS, lowrank_product for low-rank /
   TT, additive for additive models, rotated_ridge for ridge / active-subspace methods) vs off-basis problems.
3. The data arm: rank per dataset and n_train; the best learner per dataset.
4. Scaling: fit and prediction time vs n.

    python code/analysis/e7_analysis.py
Writes results/E7_report.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "code" / "analysis"))
from e3_learners import cfg_name, md  # noqa: E402

F10 = {"ppr", "as_gp", "poly_ridge", "warped_gp", "dkl", "sindy_ae_static", "cs_fourier", "cs_cosine", "kan", "deep_gp",
       "kernel_flow_gp", "lowrank_cp", "ft_als"}
BASIS = {"fourier_sparse_d5": {"cs_fourier", "cs_cosine"}, "lowrank_product_d5": {"lowrank_cp", "ft_als"},
         "additive_d10": {"ppr", "poly_ridge"}, "rotated_ridge_d5": {"as_gp", "ppr", "poly_ridge"}}


def load(exp, cell, metric):
    rows = []
    best = {}
    for f in sorted((ROOT / "results" / "raw" / exp).glob("*.jsonl")):
        for line in f.read_text(encoding="utf8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["key"] not in best or r.get("status") == "ok":
                best[r["key"]] = r
    for r in best.values():
        c = r["cfg"]
        rows.append(dict(**{k: c[k] for k in cell}, seed=c["seed"], cfg=cfg_name(c), learner=c["learner"],
                         status=r.get("status"), err=r.get(metric, np.nan) if r.get("status") == "ok" else np.nan,
                         t_fit=r.get("t_fit", np.nan), t_pred=r.get("t_pred_us", np.nan)))
    return pd.DataFrame(rows)


def ranks(D, cell):
    ok = D[D.status == "ok"]
    M = ok.groupby(cell + ["cfg"]).err.apply(lambda x: np.exp(np.log(x + 1e-12).mean())).rename("e").reset_index()
    M["rank"] = M.groupby(cell).e.rank()
    M["x_best"] = M.e / M.groupby(cell).e.transform("min")
    return M


def summary(D, M, cell, by):
    feas = D.groupby([by, "cfg"]).status.apply(lambda s: (s == "ok").mean()).rename("feasible")
    S = M.groupby([by, "cfg"]).agg(mean_rank=("rank", "mean"), x_best=("x_best", lambda x: np.exp(np.log(x).mean())))
    return S.join(feas, how="outer")


def main():
    out = ["# E7 — change-of-basis and co-learning at large n (H8)\n"]
    S = load("E7_large", ["problem", "n", "noise"], "nrmse")
    if not S.empty:
        cell = ["problem", "n", "noise"]
        M = ranks(S, cell)
        T = summary(S, M, cell, "n")
        out += [f"## 1. Synthetic arm ({(S.status == 'ok').sum()} ok fits of {len(S)}): mean rank and × best by n\n"]
        for n, g in T.groupby(level="n"):
            out += [f"### n = {n}\n", md(g.droplevel("n").sort_values("mean_rank").head(20), ".3g"), ""]
        rows = {}
        for prob, own in BASIS.items():
            g = M[M.problem == prob]
            for L in sorted(own):
                h = g[g.cfg.str.split("[").str[0] == L]
                off = M[(M.problem != prob) & (M.cfg.str.split("[").str[0] == L)]
                if len(h):
                    rows[(prob, L)] = dict(x_best_on_basis=np.exp(np.log(h.x_best).mean()),
                                           rank_on_basis=h["rank"].mean(),
                                           x_best_off_basis=np.exp(np.log(off.x_best).mean()) if len(off) else np.nan)
        out += ["## 2. H8: F10 methods on the problem built for their basis vs elsewhere\n",
                md(pd.DataFrame(rows).T, ".3g"), ""]
        out += ["## 4. Fit time [s] by n (median over feasible fits)\n",
                md(S[S.status == "ok"].groupby(["cfg", "n"]).t_fit.median().unstack("n"), ".3g"), ""]
    Dd = load("E7_data", ["dataset", "n_train"], "nrmse")
    if not Dd.empty:
        cell = ["dataset", "n_train"]
        M = ranks(Dd, cell)
        T = summary(Dd, M, cell, "n_train")
        out += [f"## 3. Data arm ({(Dd.status == 'ok').sum()} ok fits of {len(Dd)}, {Dd.dataset.nunique()} datasets)\n"]
        for n, g in T.groupby(level="n_train"):
            out += [f"### n_train = {n}\n", md(g.droplevel("n_train").sort_values("mean_rank").head(20), ".3g"), ""]
        W = M.loc[M.groupby(cell).e.idxmin()].pivot(index="dataset", columns="n_train", values="cfg")
        out += ["### Best learner per dataset and n_train\n", md(W), ""]
        F = M[M.cfg.str.split("[").str[0].isin(F10)]
        out += [f"Best F10 method's × best, per dataset: "
                f"{F.groupby('dataset').x_best.min().round(3).to_dict()}\n"]
    if len(out) == 1:
        print("no E7 records yet"); return
    (ROOT / "results" / "E7_report.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
