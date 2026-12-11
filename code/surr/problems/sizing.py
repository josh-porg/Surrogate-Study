"""Sizing test problems (block P-SIZE; STUDY D-30): closed-form engineering responses that are themselves the solutions
of optimization problems, observed through an emulated solver.

Sized finite-element outputs (R-FEA) are not samples of a smooth function: each run is a design optimization — the
thinnest wall that satisfies every failure criterion — solved by an iterative search. That origin produces the
properties that defeat stationary Gaussian processes on R-FEA (D-29): solver jitter that is independent from run to run,
tied values from a fixed search bracket, kinks where the governing criterion switches, kinks from tabulated material
data, and jumps where a discrete design choice switches. Each problem below has an exact closed-form solution (the
`clean` variant, the truth one would want) and an observed variant (what the solver returns), so a study can score a
surrogate against either.

  sz_vessel    d = 3 (radius, pressure [log], temperature). Thinnest wall of a ring-stiffened cylinder:
               t* = max(t_yield, t_buckling) with yield strength and modulus interpolated from a temperature table.
               Observed: bisection on a fixed bracket [0, t_max] with 14 halvings, on a utilisation that carries a
               ±15 % numerical ripple in t whose phase changes with the geometry (as a remeshed model's would), so the
               search stops at one of several crossings. The FEA analogue; its low fidelity is the membrane formula with a
               linear material fit (`vessel_low`).
  sz_panel     d = 4 (running load [log], panel width, stiffener mass, temperature). Lightest stiffened panel: for each
               stiffener count k = 0..10 the skin buckling/yield thickness is closed-form; the output is the skin
               thickness of the lightest k, which jumps where the optimal count changes. Observed: bisection for each
               skin thickness (fixed bracket, 14 halvings, ±2 % ripple).
  sz_pipe_d    d = 4 (flow [log], energy price, capital cost, velocity limit). Economic pipe diameter
               D* = max(D_unconstrained, D_velocity) of C(D) = A D^1.5 + B D^-5. Observed: golden-section search in log D
               (fixed bracket, 30 iterations) on a cost carrying a ±1 % ripple (an iteratively solved friction factor):
               near a flat optimum a small cost error moves the argmin by O(√ripple), here a few per cent.
  sz_pipe_c    the same search, output the optimal cost C(D_found): by the envelope theorem the value is first-order
               insensitive to the argmin error, so this output stays smooth. Pairs with sz_pipe_d to separate
               "output is a design variable" from "output is an optimal value".

Registered in SIZING, not in REGISTRY, so no existing experiment's problem list changes; problems.get finds both.
"""
from __future__ import annotations

import numpy as np

from .base import Problem

SIZING: dict[str, Problem] = {}

# temperature tables (piecewise-linear interpolation, as material databases are used in practice)
_T_NODES = np.array([300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0])
_SIG_Y = np.array([250.0, 240.0, 225.0, 200.0, 165.0, 120.0, 80.0]) * 1e6         # Pa
_E_MOD = np.array([200.0, 195.0, 188.0, 178.0, 165.0, 150.0, 130.0]) * 1e9        # Pa
_NU, _SF = 0.3, 1.5


def _phase(X, bounds):
    """Deterministic pseudo-random phase in [0, 1) per input point (a remeshed model's ripple has no smooth dependence
    on the geometry at the sampling scale). Repeatable: the same input always gives the same output."""
    U = (X - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    w = np.array([12.9898, 78.233, 37.719, 4.581, 93.989])[: X.shape[1]]
    return np.modf(np.abs(np.sin(U @ w + 0.5) * 43758.5453))[0]


def _bisect(util, lo, hi, depth):
    """Standard bisection for the smallest feasible t (util(t) ≤ 1), assuming monotonicity it does not have."""
    lo, hi = np.broadcast_arrays(np.asarray(lo, float), np.asarray(hi, float))
    lo, hi = lo.copy(), hi.copy()
    for _ in range(depth):
        mid = 0.5 * (lo + hi)
        ok = util(mid) <= 1.0
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    return hi


# ── sz_vessel ─────────────────────────────────────────────────────────────────────────────────────────────────
_VB = np.array([[0.03, 0.09], [5.0e4, 2.0e6], [300.0, 900.0]])
_KS = 500.0                    # ring-stiffening factor on the shell buckling pressure (about half the domain yield-governed)
_V_TMAX, _V_DEPTH, _V_AMP, _V_FREQ = 4.0e-3, 14, 0.15, 12.0


def _vessel_req(X):
    R, p, T = X[:, 0], X[:, 1], X[:, 2]
    sig, E = np.interp(T, _T_NODES, _SIG_Y), np.interp(T, _T_NODES, _E_MOD)
    ty = _SF * p * R / sig
    tb = R * (4 * (1 - _NU ** 2) * _SF * p / (_KS * E)) ** (1 / 3)
    return ty, tb


def vessel_clean(X):
    ty, tb = _vessel_req(X)
    return np.maximum(ty, tb)


def _vessel_solve(X, ripples):
    """ripples: (amplitude, phase per point) pairs, summed into the utilisation's numerical error."""
    ty, tb = _vessel_req(X)

    def util(t):
        lt = np.log(np.maximum(t, 1e-12))
        e = sum(a * np.sin(2 * np.pi * (_V_FREQ * lt + ph)) for a, ph in ripples)
        return np.maximum(ty / t, (tb / t) ** 3) * (1 + e)
    return _bisect(util, 0.0, _V_TMAX, _V_DEPTH)


def vessel(X):
    return _vessel_solve(X, [(_V_AMP, _phase(X, _VB))])


_V_AMP_LEVEL, _V_AMP_POINT = 0.15, 0.12


def vessel_campaign(X):
    """As vessel, with the solver error split into a part shared by every run at the same pressure (a campaign that
    meshes or brackets per load case: a fixed offset per pressure level, rough across levels and constant along them)
    and an independent part per run."""
    return _vessel_solve(X, [(_V_AMP_LEVEL, _phase(X[:, 1:2], _VB[1:2])), (_V_AMP_POINT, _phase(X, _VB))])


def vessel_low(X):
    """Low fidelity: membrane (yield) formula with a linear fit of the strength table; no buckling, no table kinks."""
    R, p, T = X[:, 0], X[:, 1], X[:, 2]
    sig = np.polyval(np.polyfit(_T_NODES, _SIG_Y, 1), T)
    return _SF * p * R / sig


# ── sz_panel ──────────────────────────────────────────────────────────────────────────────────────────────────
_PB = np.array([[1.0e4, 1.0e6], [0.3, 1.2], [0.5, 5.0], [300.0, 700.0]])
_RHO, _KMAX = 7850.0, 10
_P_TMAX, _P_DEPTH, _P_AMP, _P_FREQ = 2.0e-2, 14, 0.02, 12.0


def _panel_skin(X):
    N, W, T = X[:, 0], X[:, 1], X[:, 3]
    sig, E = np.interp(T, _T_NODES, _SIG_Y), np.interp(T, _T_NODES, _E_MOD)
    k = np.arange(_KMAX + 1)[None, :]
    b = W[:, None] / (k + 1)
    tbk = (_SF * N[:, None] * 12 * (1 - _NU ** 2) * b ** 2 / (4 * np.pi ** 2 * E[:, None])) ** (1 / 3)
    tyk = np.broadcast_to((_SF * N / sig)[:, None], tbk.shape)
    return tbk, tyk, k


def _panel_pick(t, X, k):
    mass = _RHO * X[:, 1:2] * t + k * X[:, 2:3]                      # skin + stiffeners, kg per m of span
    return t[np.arange(len(t)), np.argmin(mass, axis=1)]


def panel_clean(X):
    tbk, tyk, k = _panel_skin(X)
    return _panel_pick(np.maximum(tbk, tyk), X, k)


def panel(X):
    tbk, tyk, k = _panel_skin(X)
    ph = _phase(X, _PB)[:, None] + 0.37 * k                            # each candidate design is its own model
    util = lambda t: (np.maximum(tyk / t, (tbk / t) ** 3)
                      * (1 + _P_AMP * np.sin(2 * np.pi * (_P_FREQ * np.log(np.maximum(t, 1e-12)) + ph))))
    t = _bisect(util, np.zeros_like(tbk), np.full_like(tbk, _P_TMAX), _P_DEPTH)
    return _panel_pick(t, X, k)


# ── sz_pipe_d / sz_pipe_c ─────────────────────────────────────────────────────────────────────────────────────
_QB = np.array([[0.01, 1.0], [0.05, 0.30], [500.0, 3000.0], [1.5, 4.0]])
_D_LO, _D_HI, _G_ITERS, _G_AMP, _G_FREQ = 0.02, 2.0, 30, 0.01, 12.0


def _pipe_coef(X):
    Q, e, a, vmax = X.T
    A = 0.1 * a                                                            # annualised capital, per m per m^1.5
    B = e * 8000.0 * 0.02 * 1000.0 * 8 * Q ** 3 / (np.pi ** 2 * 0.75 * 1000.0)   # annual pumping cost coefficient
    Dv = np.sqrt(4 * Q / (np.pi * vmax))
    return A, B, Dv


def _pipe_cost(D, A, B):
    return A * D ** 1.5 + B / D ** 5


def _pipe_exact(X):
    A, B, Dv = _pipe_coef(X)
    D = np.maximum((5 * B / (1.5 * A)) ** (1 / 6.5), Dv)
    return D, _pipe_cost(D, A, B)


def _pipe_search(X):
    A, B, Dv = _pipe_coef(X)
    ph = _phase(X, _QB)
    cost = lambda D: _pipe_cost(D, A, B) * (1 + _G_AMP * np.sin(2 * np.pi * (_G_FREQ * np.log(D) + ph)))
    g = (np.sqrt(5) - 1) / 2
    lo, hi = np.full(len(X), np.log(_D_LO)), np.full(len(X), np.log(_D_HI))
    for _ in range(_G_ITERS):                                              # golden section in log D (re-evaluating)
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        left = cost(np.exp(x1)) < cost(np.exp(x2))
        hi = np.where(left, x2, hi)
        lo = np.where(left, lo, x1)
    D = np.maximum(np.exp(0.5 * (lo + hi)), Dv)                            # velocity limit enforced by projection
    return D, _pipe_cost(D, A, B)


def pipe_d_clean(X): return _pipe_exact(X)[0]
def pipe_c_clean(X): return _pipe_exact(X)[1]
def pipe_d(X): return _pipe_search(X)[0]
def pipe_c(X): return _pipe_search(X)[1]


def _reg(name, fn, bounds, tags, desc, log_axes):
    p = Problem(name=name, fn=fn, bounds=bounds.copy(), block="P-SIZE", category="sizing", tags=tags, desc=desc)
    p.log_axes = log_axes
    SIZING[name] = p
    return p


for _nm, _obs, _cl, _b, _tags, _desc, _la in [
        ("sz_vessel", vessel, vessel_clean, _VB, ("active_set_switch", "table_kinks", "solver_jitter", "ties"),
         "thinnest stiffened-cylinder wall, max(yield, buckling), bisection on a rippled utilisation", (1,)),
        ("sz_vessel_campaign", vessel_campaign, vessel_clean, _VB,
         ("active_set_switch", "table_kinks", "level_offsets", "ties"),
         "as sz_vessel, the solver error a fixed offset per pressure level (shared discretisation)", (1,)),
        ("sz_panel", panel, panel_clean, _PB, ("discrete_choice_jumps", "table_kinks", "solver_jitter", "ties"),
         "skin thickness of the lightest stiffened panel over stiffener counts 0-10", (0,)),
        ("sz_pipe_d", pipe_d, pipe_d_clean, _QB, ("argmin_output", "flat_optimum", "active_bound_kink"),
         "economic pipe diameter by golden section on a rippled cost (argmin output)", (0,)),
        ("sz_pipe_c", pipe_c, pipe_c_clean, _QB, ("value_output", "active_bound_kink"),
         "optimal annual cost at the searched diameter (value output)", (0,))]:
    _p = _reg(_nm, _obs, _b, _tags, _desc + " (observed through the emulated solver)", _la)
    _q = _reg(_nm + "_clean", _cl, _b, _tags[:2], _desc + " (exact closed form)", _la)
    _p.clean, _q.clean = _q, _q
