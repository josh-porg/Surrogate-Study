"""E8n analysis: the complexity predictions of paper Sec. 8b at large n (STUDY D-24).

1. The model's own evaluation cost c_M vs n (exact GP: O(nd) mean, O(n²) with sd; sparse GP: independent of n), with
   a log-log slope fit per learner and dimension.
2. Upscaled evaluation cost c_U (should not depend on n), speed-up c_M / c_U, build time, and the break-even budget
   N* = (t_build) / (c_M − c_U) of Eq. (upscale_breakeven), with accuracy (NRMSE vs truth and vs the model).
3. Grid compression (TT-SVD, Tucker/HOSVD): storage, evaluation cost and error against the uncompressed grid.

    python code/analysis/e8n_analysis.py
Writes results/E8n_report.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "code" / "analysis"))
from e3_learners import md  # noqa: E402


def load():
    from surr.problems import get
    T, U, C = [], [], []
    for f in sorted((ROOT / "results" / "raw" / "E8n").glob("*.jsonl")):
        for line in f.read_text(encoding="utf8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") != "ok":
                continue
            c = r["cfg"]; t = dict(problem=c["problem"], d=get(c["problem"]).d, learner=c["learner"], n=c["n"],
                                   seed=c["seed"])
            T.append(dict(t, t_fit=r["t_fit"], nrmse=r["nrmse_model"], cM1=r["cM_b1_us"], cMb=r["cM_b4096_us"],
                          cMsd=r.get("cM_std_b1_us", np.nan)))
            for u, v in r["upscalers"].items():
                if "t_build" in v:
                    U.append(dict(t, up=u, t_build=v["t_build"], nrmse=v["nrmse"], added=v["added"], cU1=v["cU_b1_us"],
                                  cUb=v["cU_b4096_us"], cM1=r["cM_b1_us"]))
            for k, v in r.get("compression", {}).items():
                C.append(dict(t, comp=k, storage=v["storage"], nrmse=v["nrmse"], eval_us=v["eval_us"],
                              t_build=v.get("t_build", v.get("t_grid"))))
    return pd.DataFrame(T), pd.DataFrame(U), pd.DataFrame(C)


def slope(g, col):
    g = g.groupby("n")[col].median()
    return float(np.polyfit(np.log(g.index), np.log(g.values), 1)[0]) if len(g) > 1 else np.nan


def main():
    T, U, C = load()
    if T.empty:
        print("no E8n records yet"); return
    out = ["# E8n — evaluation cost, upscaling and compression at large n (paper Sec. 8b)\n",
           "Times are medians over seeds, µs per point; batch 1 is the optimizer's case.\n"]
    M = T.groupby(["learner", "d", "n"])[["t_fit", "cM1", "cMb", "cMsd", "nrmse"]].median()
    out += ["## 1. The intermediate model\n", md(M, ".3g"), ""]
    S = {(L, d): dict(slope_mean_b4096=slope(g, "cMb"), slope_sd_b1=slope(g, "cMsd"), slope_fit=slope(g, "t_fit"))
         for (L, d), g in T.groupby(["learner", "d"])}
    out += ["Log-log slopes in n (prediction: exact GP mean 1, sd 2, fit 3; sparse GP ≈ 0 for prediction):\n",
            md(pd.DataFrame(S).T, ".2f"), ""]
    if not U.empty:
        G = U.groupby(["learner", "d", "n", "up"])[["t_build", "cU1", "cM1", "nrmse", "added"]].median()
        G["speedup_b1"] = G.cM1 / G.cU1
        G["breakeven_N"] = np.where(G.cM1 > G.cU1, G.t_build * 1e6 / (G.cM1 - G.cU1), np.inf)
        out += ["## 2. Upscalers: build, evaluation, speed-up and the break-even budget N* (evaluations)\n",
                md(G, ".3g"), ""]
        SU = {(L, d, u): dict(slope_cU=slope(g, "cU1")) for (L, d, u), g in U.groupby(["learner", "d", "up"])}
        out += ["Log-log slope of c_U in n (prediction 0):\n", md(pd.DataFrame(SU).T, ".2f"), ""]
    if not C.empty:
        K = C.groupby(["learner", "d", "n", "comp"])[["storage", "eval_us", "nrmse", "t_build"]].median()
        out += ["## 3. Grid compression\n", md(K, ".3g"), ""]
    (ROOT / "results" / "E8n_report.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
