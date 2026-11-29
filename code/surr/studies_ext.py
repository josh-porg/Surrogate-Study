"""Task functions for the extensions of 2026-11-28 (STUDY D-24): E11_mf (multi-fidelity on the real FEA data), E8n
(upscaling and grid compression at large n: the complexity check of paper Sec. 8b) and E7 on public tabular datasets
(D-LARGE). The synthetic large-n part of E7 uses runner.task_learner unchanged."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# ── E11_mf: E6's multi-fidelity methods on R-FEA (local only; real data) ─────────────────────────────────────
def task_rfea_mf(cfg):
    """One MF method on the thesis FEA cache. The low fidelity (log t_scalar) is free and known at every one of the 623
    runs, so the LF data are all runs (inputs only; including the held-out ones, as a free model would be); the high
    fidelity (log t_fem) is known on n_H runs drawn from the 80 % training part of the seed's split (the same split
    and test set as task_rfea). Scored on the 20 % test runs as E11: relative RMSE of t_fem, NRMSE of log t_fem,
    optimizer proxy. Also records the pilot r² between the fidelities on the n_H runs (the E6 decision rule)."""
    import warnings
    warnings.filterwarnings("ignore")
    from surr import multifidelity as M
    from surr.studies import _rank_proxy, rfea_data
    X, tfem, tsc = rfea_data()
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(X)); cut = int(0.8 * len(X))
    tr, te = perm[:cut], perm[cut:]
    nH = cfg["n_H"]
    hi = np.random.default_rng(1000 + cfg["seed"]).choice(tr, min(nH, len(tr)), replace=False)
    yL, yH = np.log(tsc), np.log(tfem)
    kw = {"base": cfg["base"]} if "base" in cfg else {}
    kw.update(cfg.get("mf_kw") or {})
    t0 = time.perf_counter()
    m = M.make_mf(cfg["method"], seed=cfg["seed"], **kw).fit(X, yL, X[hi], yH[hi])
    t_fit = time.perf_counter() - t0
    lp = m.predict(X[te]); true = tfem[te]
    out = dict(status="ok", t_fit=t_fit, n_H=int(len(hi)),
               rel_rmse=float(np.sqrt(np.mean(((np.exp(lp) - true) / true) ** 2))),
               nrmse_log=float(np.sqrt(np.mean((lp - np.log(true)) ** 2)) / np.log(true).std()),
               pilot_r2=float(np.corrcoef(yL[hi], yH[hi])[0, 1] ** 2),
               rel_rmse_scalar_only=float(np.sqrt(np.mean(((tsc[te] - true) / true) ** 2))))
    if hasattr(m, "choice"):
        out["choice"] = m.choice
    out.update(_rank_proxy(lp, np.log(true)))
    return out


# ── E8n: evaluation cost at large n, upscaling and compression (paper Sec. 8b, Eq. upscale_breakeven) ─────────
def _time_per_point(fn, U, reps):
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(U)
    return (time.perf_counter() - t0) / (reps * len(U)) * 1e6           # µs per point


def task_e8n(cfg):
    """Fit one intermediate model at large n, then measure what Sec. 8b predicts: the model's own evaluation cost
    c_M (mean; mean + sd) at batch 1 and batch 4096, each upscaler's build time, c_U and accuracy, and the grid
    compressions (TT-SVD, HOSVD at ranks 2-16) of the tensor grid: storage, evaluation cost, error vs the truth."""
    import warnings
    warnings.filterwarnings("ignore")
    from surr import compress as C, problems as P, samplers as S, upscalers as UP
    from surr.learners import REGISTRY, make
    p = P.get(cfg["problem"]); d, n, seed = p.d, cfg["n"], cfg["seed"]
    L = REGISTRY[cfg["learner"]]
    if L.max_n and n > L.max_n:
        return dict(status="infeasible")
    U = S.sobol(n, d, seed=seed); y = p.f_unit(U)
    T = S.sobol(4096, d, seed=10_000 + seed); yt = p.f_unit(T); sc = float(yt.std())
    nr = lambda v: float(np.sqrt(np.mean((v - yt) ** 2)) / sc)
    t0 = time.perf_counter(); m = make(cfg["learner"], seed=seed).fit(U, y); t_fit = time.perf_counter() - t0
    pm = m.predict(T)
    out = dict(status="ok", t_fit=t_fit, nrmse_model=nr(pm),
               cM_b1_us=_time_per_point(m.predict, T[:1], 50), cM_b4096_us=_time_per_point(m.predict, T, 1))
    if m.predict_std(T[:2]) is not None:
        out["cM_std_b1_us"] = _time_per_point(lambda V: (m.predict(V), m.predict_std(V)), T[:1], 20)
    ups = {}
    for name, kw in [("tensor_spline", {"m": 12}), ("tensor_spline", {"m": 24}), ("tt_grid", {}),
                     ("pou_quadratics", {}), ("smolyak_grid", {})]:
        tag = name + (f"[m={kw['m']}]" if "m" in kw else "")
        t0 = time.perf_counter()
        try:
            s = UP.build(name, m, d, U=U, y=y, **{**kw, **({"seed": seed} if name in ("tt_grid", "pou_quadratics")
                                                           else {})})
        except MemoryError as ex:
            ups[tag] = dict(infeasible=str(ex)[:100]); continue
        except Exception as ex:
            ups[tag] = dict(error=f"{type(ex).__name__}: {ex}"[:140]); continue
        tb = time.perf_counter() - t0
        ps = s.predict(T)
        ups[tag] = dict(t_build=tb, nrmse=nr(ps), added=float(np.sqrt(np.mean((ps - pm) ** 2)) / sc),
                        cU_b1_us=_time_per_point(s.predict, T[:1], 50), cU_b4096_us=_time_per_point(s.predict, T, 1))
    out["upscalers"] = ups
    # compression of the dense grid (feasible grids only): the E7 compression sub-study
    comp = {}
    mm = 24 if d <= 3 else (12 if d <= 5 else 0)
    if mm:
        ax = np.linspace(0, 1, mm)
        Gp = np.array(np.meshgrid(*[ax] * d, indexing="ij")).reshape(d, -1).T
        t0 = time.perf_counter(); G = m.predict(Gp).reshape([mm] * d); t_grid = time.perf_counter() - t0
        comp["full"] = dict(m=mm, storage=int(G.size), t_grid=t_grid, nrmse=nr(C.full_eval(G, T)),
                            eval_us=_time_per_point(lambda V: C.full_eval(G, V), T, 1))
        for r in (2, 4, 8, 16):
            t0 = time.perf_counter(); tt = C.tt_svd(G, r); tb = time.perf_counter() - t0
            comp[f"tt[r={r}]"] = dict(storage=C.storage("tt", tt), t_build=tb, nrmse=nr(C.tt_eval(tt, T)),
                                      eval_us=_time_per_point(lambda V: C.tt_eval(tt, V), T, 1))
            if r ** d <= 2e6:
                t0 = time.perf_counter(); h = C.hosvd(G, r); tb = time.perf_counter() - t0
                comp[f"tucker[r={r}]"] = dict(storage=C.storage("tucker", h), t_build=tb,
                                              nrmse=nr(C.hosvd_eval(*h, T)),
                                              eval_us=_time_per_point(lambda V: C.hosvd_eval(*h, V), T, 1))
    out["compression"] = comp
    return out


# ── E7 on public tabular data (D-LARGE; OpenML-CTR23, code/data_tools/fetch_ctr23.py) ─────────────────────────
DATA = ROOT / "data" / "public" / "ctr23"
_DS = {}


def dataset(name):
    if name not in _DS:
        A = np.loadtxt(DATA / f"{name}.csv", delimiter=",", skiprows=1)
        _DS[name] = (A[:, :-1], A[:, -1])
    return _DS[name]


def ctr23_names():
    man = DATA / "manifest.json"
    return sorted(json.loads(man.read_text(encoding="utf8"))) if man.exists() else []


def task_e7data(cfg):
    """One learner on one public dataset: random 80/20 split by seed (test set depends only on the seed, so learners
    and training sizes are paired), training part subsampled to n_train; inputs min-max scaled on the training part;
    target standardised on it. Scored on the test part: NRMSE (RMSE / std of the test target) and R²."""
    import warnings
    warnings.filterwarnings("ignore")
    from surr.learners import REGISTRY, make
    X, y = dataset(cfg["dataset"])
    L = REGISTRY[cfg["learner"]]
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(X)); cut = int(0.8 * len(X))
    tr, te = perm[:cut], perm[cut:]
    if cfg["n_train"] > len(tr):
        return dict(status="infeasible", error="dataset too small")
    tr = np.random.default_rng(1000 + cfg["seed"]).choice(tr, cfg["n_train"], replace=False)
    if (L.max_n and len(tr) > L.max_n) or (L.max_d and X.shape[1] > L.max_d):
        return dict(status="infeasible")
    if hasattr(L, "feasible") and not L.feasible(len(tr), X.shape[1]):
        return dict(status="infeasible", error="cost wall")
    lo, hi = X[tr].min(0), X[tr].max(0); span = np.where(hi > lo, hi - lo, 1.0)
    Z = lambda A: np.clip((A - lo) / span, 0, 1)
    t0 = time.perf_counter()
    mdl = make(cfg["learner"], seed=cfg["seed"], **cfg.get("kw", {})).fit(Z(X[tr]), y[tr])
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter(); pr = mdl.predict(Z(X[te])); t_pred = (time.perf_counter() - t0) / len(te)
    err = pr - y[te]
    return dict(status="ok", t_fit=t_fit, t_pred_us=1e6 * t_pred,
                nrmse=float(np.sqrt(np.mean(err ** 2)) / y[te].std()),
                r2=float(1 - np.mean(err ** 2) / y[te].var()))
