"""Smoke tests for the extensions of 2026-11-28 (STUDY D-24): one task of every new kind and experiment.

    python code/tests/test_extensions_d24.py          (E11 tasks read the local FEA cache; skipped where it is absent)
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
from surr import runner, studies  # noqa: E402
from surr.runner import EXPERIMENTS, KINDS  # noqa: E402


def one(exp, pick):
    rows = [c for c in EXPERIMENTS[exp]() if pick(c)]
    assert rows, exp
    t0 = time.perf_counter()
    r = KINDS[rows[0]["kind"]](rows[0])
    assert r.get("status") in ("ok", "infeasible"), (exp, r)
    return r, time.perf_counter() - t0


def test_e6_abl_default_reproduces_e6():
    c = dict(kind="e6", exp="E6_mf", mfproblem="mf_linear__smooth_trig_d2", nH=20, ratio=4, seed=0,
             method="ar1_cokriging")
    a = studies.task_e6(c)["nrmse"]
    b = studies.task_e6({**c, "mf_kw": {}})["nrmse"]
    assert a == b
    return a


def test_all():
    out = {}
    out["E6_abl"] = one("E6_abl", lambda c: c["mfproblem"] == "mf_linear__smooth_trig_d2" and c["nH"] == 6)
    out["E9b_ctrl"] = one("E9b_ctrl", lambda c: c["problem"] == "branin" and c["level"] == 0.0)
    out["E8n"] = one("E8n", lambda c: c["problem"] == "smooth_trig_d2" and c["n"] == 500)
    out["E7_large"] = one("E7_large", lambda c: c["n"] == 1000 and c["learner"] == "catboost")
    out["E7_large_infeasible"] = one("E7_large", lambda c: c["n"] == 30_000 and c["learner"] == "gp")
    out["E7_data"] = one("E7_data", lambda c: c["dataset"] == "airfoil_self_noise" and c["n_train"] == 1000
                         and c["learner"] == "gp")
    out["E4_mechanisms_rat_ls"] = one("E4_mechanisms", lambda c: c["learner"] == "rat_ls" and c["transform"] == "rotate")
    if studies.RFEA.exists():
        out["E11_mf_smt_mfk"] = one("E11_mf", lambda c: c["method"] == "smt_mfk" and c["n_H"] == 20)
        out["E11_mf_cv_select"] = one("E11_mf", lambda c: c["method"] == "cv_select" and c["n_H"] == 40)
        out["E11_al_tead"] = one("E11_al", lambda c: c["rule"] == "tead")
    return out


if __name__ == "__main__":
    print("E6_abl default = E6:", test_e6_abl_default_reproduces_e6())
    for k, (r, t) in test_all().items():
        brief = {a: (round(v, 4) if isinstance(v, float) else v) for a, v in r.items()
                 if a not in ("upscalers", "compression", "fits", "tb")}
        print(f"{k} ({t:.0f} s): {brief}")
        if k == "E8n":
            print("   upscalers:", {u: {a: round(b, 3) for a, b in v.items() if isinstance(b, float)}
                                    for u, v in r["upscalers"].items()})
            print("   compression:", {u: (v["storage"], round(v["nrmse"], 4), round(v["eval_us"], 1))
                                      for u, v in r["compression"].items()})
    print("ok")
