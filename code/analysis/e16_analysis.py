"""E16 analysis (D-25): ANOVA-structured learners (additive GPs, ANOVA-kernel GP, RS-HDMR) on E3's own cells.

Each E16 fit is paired with the E3 records of the same cell (problem, n, noise, level, seed 0-4).
1. Per learner: geometric-mean ratio to the plain GP and to the per-cell best E3 method, share of cells won against
   each, and the share of cells where it would be the new per-cell best. Wilcoxon over problems.
2. By problem category: where ANOVA structure pays (additive, low-rank, smooth) and where it costs (ridge, rotated,
   interacting structure).
3. By samples per dimension.

    python code/analysis/e16_analysis.py
Writes results/E16_report.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "code" / "analysis"))
from e3_learners import load, md  # noqa: E402
from e3s_tuning import CELL, load_tuned, problem_wilcoxon  # noqa: E402

FL = 1e-12


def main():
    T = load_tuned("E16_anova", extra=set())
    if T.empty:
        print("no E16 records yet"); return
    E, _ = load()
    E = E[(E.src == "E3") & (E.seed < 5)]
    best = E.groupby(CELL).nrmse.min().rename("best")
    gp = E[E.cfg == "gp"].set_index(CELL).nrmse.rename("gp")
    J = T.join(best, on=CELL).join(gp, on=CELL).dropna(subset=["best"])
    J["lr_gp"] = np.log((J.nrmse_t + FL) / (J.gp + FL)); J["lr_best"] = np.log((J.nrmse_t + FL) / (J.best + FL))
    m = J.merge(E[["problem", "n", "m"]].drop_duplicates(), on=["problem", "n"], how="left")
    out = [f"# E16 — ANOVA-structured learners on E3's cells ({len(J)} fits, {J.problem.nunique()} problems)\n",
           "Ratios < 1: the ANOVA learner has lower test NRMSE. 'best E3' = the per-cell best of all E3 methods (oracle).\n"]
    R = J.groupby("tuned").apply(lambda g: pd.Series(dict(
        cells=len(g), vs_gp=np.exp(g.lr_gp.mean()), beats_gp=(g.lr_gp < 0).mean(), p_gp=problem_wilcoxon(g.lr_gp, g.problem),
        vs_best_E3=np.exp(g.lr_best.mean()), new_best=(g.lr_best < 0).mean())), include_groups=False)
    out += ["## 1. Overall\n", md(R, ".3g"), ""]
    C = J.groupby(["cat", "tuned"]).lr_gp.agg(lambda x: f"{np.exp(x.mean()):.2f} ({(x < 0).mean():.0%})").unstack("tuned")
    out += ["## 2. Ratio to the plain GP by problem category (share of cells better)\n", md(C), ""]
    N = m.groupby(["m", "tuned"]).lr_best.agg(lambda x: np.exp(x.mean())).unstack("tuned")
    out += ["## 3. Ratio to the per-cell best E3 method by samples per dimension\n", md(N, ".3g"), ""]
    (ROOT / "results" / "E16_report.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
