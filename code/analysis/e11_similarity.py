"""Which synthetic problems does R-FEA resemble, and does resemblance predict which learner wins there? (STUDY D-29)

The E10 selector features (e10_selector.features_xy: fit-based R² of linear / quadratic / 5-NN / forest models and their
gaps, y-shape, nearest-neighbour roughness, nearest-better and top-10 % dispersion, anisotropy) are computed for
  - R-FEA training sets exactly as E11 draws them (80/20 split by seed, subsample n_train; y = log t_fem), and
  - the E3 benchmark training sets at matched density m = n/d (R-FEA n = 60 ↔ m = 20, n = 140 ↔ m = 50,
    n = all (498) ↔ m = 100), noise none / additive / numerical at 1 % and 10 %, seeds 0-2.
Synthetic features are cached in the E10 feature file (identical computation and keys), so E10 reuses them.

Distance: Euclidean on features standardised by the synthetic sets of the same m (median / IQR); size features (d,
log m) are excluded, the density being matched. Each R-FEA set's distance to a synthetic cell (problem, noise, level)
is averaged over seeds; the k nearest cells are reported.
Transfer test: the E3 learner ranking restricted to the k nearest cells (mean log NRMSE ratio to the cell's best) vs
the R-FEA ranking at the matched size (direct use; mean log relative RMSE over the 30 splits), Spearman ρ — against
the ranking over all E3 cells at that density and against k random cells (500 draws).

    python code/analysis/e11_similarity.py [--workers 4]
Writes results/E11_similarity.md (aggregate statistics only: the real data stay on this machine).
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "code" / "analysis"))
import e10_selector as E10  # noqa: E402
from e3_learners import md  # noqa: E402

MATCH = {60: 20, 140: 50, "all": 100}
NOISES = [("none", 0.0), ("additive", 0.01), ("additive", 0.1), ("numerical", 0.01), ("numerical", 0.1)]
SEEDS = range(3)
FEATS = ["skew", "kurt", "ties", "r2_lin", "r2_quad", "r2_knn", "r2_rf", "gap_quad_lin", "gap_rf_quad",
         "gap_knn_quad", "nn_dy", "nbc_ratio", "disp_top10", "aniso_top", "eff_dim90"]
K = 5


def e3_results():
    from e3_learners import load
    df, _ = load()
    return df[(df.src == "E3") & df.m.isin(MATCH.values())]


def synthetic(workers, e3):
    want = e3[["problem", "n", "noise", "level", "seed"]].drop_duplicates()
    want = want[want.seed.isin(SEEDS) & want.apply(lambda r: (r.noise, r.level) in NOISES, axis=1)]
    have = pd.read_csv(E10.FEAT) if E10.FEAT.exists() else pd.DataFrame(columns=E10.KEYCOLS)
    hk = set(map(tuple, have[E10.KEYCOLS].astype(str).values))
    todo = [r for r in want.itertuples(index=False) if tuple(map(str, r)) not in hk]
    print(f"synthetic features: {len(want)} wanted, {len(todo)} to compute", flush=True)
    if todo:
        new = not E10.FEAT.exists()
        with E10.FEAT.open("a", newline="", encoding="utf8") as fh, ProcessPoolExecutor(workers) as ex:
            w = None
            futs = [ex.submit(E10.features, *r) for r in todo]
            for k, fu in enumerate(as_completed(futs), 1):
                try:
                    row = fu.result()
                except Exception as e:
                    print("  failed:", repr(e)[:200], flush=True); continue
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    if new:
                        w.writeheader()
                w.writerow(row); fh.flush()
                if k % 200 == 0:
                    print(f"  {k}/{len(todo)}", flush=True)
    F = pd.read_csv(E10.FEAT)
    F = F.merge(want.astype({"n": int}), on=E10.KEYCOLS)
    F["m"] = (F.n / F.d).round().astype(int)
    return F


def rfea_features():
    from surr.studies import rfea_data
    X, tfem, _ = rfea_data()
    rows = []
    for n in MATCH:
        for sd in range(5):
            rng = np.random.default_rng(sd)
            perm = rng.permutation(len(X)); cut = int(0.8 * len(X)); tr = perm[:cut]
            if n != "all":
                tr = np.random.default_rng(1000 + sd).choice(tr, n, replace=False)
            rows.append(dict(n=n, seed=sd) | E10.features_xy(X[tr], np.log(tfem[tr])))
    return pd.DataFrame(rows)


def main(workers):
    import e11_analysis as A
    e3 = e3_results()
    S = synthetic(workers, e3)
    R = rfea_features()
    rf = A.load()
    out = ["# R-FEA among the synthetic problems: nearest neighbours in selector-feature space\n",
           "Features standardised per density by the synthetic sets (median / IQR); size features excluded. Distance "
           "averaged over 5 R-FEA training sets and 3 synthetic seeds.\n"]
    rng = np.random.default_rng(0)
    rows = []
    for n, m in MATCH.items():
        Sm = S[S.m == m]
        med, iqr = Sm[FEATS].median(), (Sm[FEATS].quantile(0.75) - Sm[FEATS].quantile(0.25)).replace(0, 1.0)
        Zs = ((Sm[FEATS] - med) / iqr).to_numpy()
        Zr = ((R[R.n == n][FEATS] - med) / iqr).to_numpy()
        D = np.sqrt(((Zr[:, None, :] - Zs[None]) ** 2).sum(-1)).mean(0)
        cell = Sm[["problem", "noise", "level", "cat", "d"]].copy() if "cat" in Sm else Sm[["problem", "noise", "level", "d"]].copy()
        cell["dist"] = D
        C = cell.groupby(["problem", "noise", "level"], as_index=False).agg(dist=("dist", "mean"), d=("d", "first"))
        C = C.sort_values("dist").reset_index(drop=True)
        cat = e3.drop_duplicates("problem").set_index("problem").cat
        C["category"] = C.problem.map(cat)
        out += [f"## n = {n} (synthetic density m = {m})\n", md(C.head(10).set_index("problem"), ".3g"), ""]
        # R-FEA feature profile vs the synthetic quartiles
        prof = pd.DataFrame({"R-FEA": R[R.n == n][FEATS].mean(), "synthetic 25%": Sm[FEATS].quantile(0.25),
                             "synthetic 50%": Sm[FEATS].median(), "synthetic 75%": Sm[FEATS].quantile(0.75)})
        if n == "all":
            out += ["Feature profile (R-FEA mean over training sets vs the synthetic distribution):\n", md(prof, ".3g"), ""]
        # ranking transfer
        e = e3[e3.m == m]
        e = e.assign(lr=np.log(e.nrmse + 1e-12))
        e["lr"] = e.lr - e.groupby(["problem", "noise", "level", "seed"]).lr.transform("min")
        score = e.groupby(["problem", "noise", "level", "cfg"]).lr.mean().unstack("cfg")
        target = np.log(rf[(rf.n == n) & (rf.use == "direct")].groupby("cfg").rel.mean())
        common = [c for c in score.columns if c in target.index]

        def rho(idx):
            s = score.loc[idx, common].mean()
            return stats.spearmanr(s, target[common]).statistic
        near = [tuple(r) for r in C[["problem", "noise", "level"]].head(K).itertuples(index=False)]
        allc = list(score.index)
        rnd = [rho([allc[i] for i in rng.choice(len(allc), K, replace=False)]) for _ in range(500)]
        rows.append({"n": n, "learners": len(common), f"ρ, {K} nearest cells": rho(near), "ρ, all cells": rho(allc),
                     f"ρ, {K} random cells (median)": np.nanmedian(rnd),
                     "share of random draws ≥ nearest": np.mean(np.array(rnd) >= rho(near))})
    out += [f"## Does resemblance predict the learner ranking on R-FEA? (Spearman ρ with the R-FEA ranking, direct "
            f"use)\n", md(pd.DataFrame(rows).set_index("n"), ".3g"), ""]
    (ROOT / "results" / "E11_similarity.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4)
    main(ap.parse_args().workers)
