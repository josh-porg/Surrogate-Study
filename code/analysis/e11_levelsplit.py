"""Does the R-FEA learner ranking depend on how the test runs are chosen? (STUDY D-30)

E11 scores learners on a random 80/20 split of the 623 runs. The runs lie on shared input levels (80 pressures, 84
radii, 32 temperatures), so a random split leaves almost every test run on a level that also appears in training. A
learner can then profit from structure tied to individual levels, which is no help at a new design point. Here the
same learners (direct use, log t_fem from the three scaled inputs; the study's own implementations) are scored by
10-fold cross-validation on all runs, folds drawn
  random            over runs (as E11),
  pressure levels   whole pressure levels held out (GroupKFold), and
  radius levels     whole radius levels held out.
Metric: relative RMSE of t_fem (the E11 metric), pooled over folds.

    python code/analysis/e11_levelsplit.py [--workers 6]
Writes results/E11_levelsplit.md (aggregate statistics only).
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

LEARNERS = ["gp", "hetgp", "smt_krg", "ens_press", "rbf_tps", "catboost", "xgb", "extratrees", "rf"]
SPLITS = ["random", "pressure levels", "radius levels"]


def folds(split):
    import pandas as pd
    from sklearn.model_selection import GroupKFold, KFold
    from surr.studies import RFEA
    d = pd.read_csv(RFEA)
    d = d[d.fem_converged & ~d.floor_bound & (d.t_fem_raw_m > 0) & (d.t_scalar_m > 0) & (d.TMF_raw > 0)]
    n = len(d)
    if split == "random":
        return list(KFold(10, shuffle=True, random_state=0).split(np.zeros(n)))
    g = d.p_pa.values if split == "pressure levels" else d.R_duct_m.values
    return list(GroupKFold(10).split(np.zeros(n), groups=g))


def run(args):
    import warnings
    warnings.filterwarnings("ignore")
    from surr.learners import make
    from surr.studies import rfea_data
    learner, split = args
    X, tfem, _ = rfea_data()
    y = np.log(tfem)
    pred = np.zeros(len(y))
    for k, (tr, te) in enumerate(folds(split)):
        pred[te] = make(learner, seed=k).fit(X[tr], y[tr]).predict(X[te])
    return dict(learner=learner, split=split, rel=float(np.sqrt(np.mean(((np.exp(pred) - tfem) / tfem) ** 2))))


def main(workers):
    from e3_learners import md
    with ProcessPoolExecutor(workers) as ex:
        D = pd.DataFrame(list(ex.map(run, [(L, s) for L in LEARNERS for s in SPLITS])))
    T = D.pivot(index="learner", columns="split", values="rel")[SPLITS].sort_values("random")
    R = T.rank()
    out = ["# R-FEA: the learner ranking under three ways of choosing the test runs\n",
           "Relative RMSE of t_fem, 10-fold cross-validation on all 623 runs, direct use.\n", md(T, ".3f"), "",
           "Rank (1 = best):\n", md(R, ".0f"), ""]
    (ROOT / "results" / "E11_levelsplit.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6)
    main(ap.parse_args().workers)
