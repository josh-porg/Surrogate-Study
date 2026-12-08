"""ANOVA-structured learners (added 2026-12-07, STUDY D-25): surrogates built on the functional ANOVA / HDMR
decomposition f = f0 + Σ f_i(x_i) + Σ f_ij(x_i, x_j) + ...

  gp_add1   additive GP: first-order terms only                          Duvenaud, Nickisch & Rasmussen 2011
  gp_add2   additive GP up to second-order interactions                  Duvenaud et al. 2011
  gp_anova  GP with the full ANOVA kernel, one variance per order        Durrande et al. 2013; Duvenaud et al. 2011
  rs_hdmr   random-sampling HDMR: first- and second-order components in  Li, Rosenthal & Rabitz 2001
            orthonormal shifted Legendre polynomials, ridge by CV

The additive-GP kernel is k(x, x') = Σ_{r ≤ R} σ_r² e_r(z_1, ..., z_d) with z_i = exp(−(x_i − x'_i)² / 2ℓ_i²) and e_r the
r-th elementary symmetric polynomial (Newton–Girard from power sums), so order r carries all r-way interactions.
Hyper-parameters (ℓ, σ_r, noise) by ML-II with L-BFGS in torch. Cut-HDMR, which needs evaluations along cuts through a
reference point, is a self-designing method: surr.selfdesign.CutHDMR (E14x).
"""
from __future__ import annotations

import numpy as np

from .base import Learner, register


def _esym(Z, R):
    """Elementary symmetric polynomials e_1..e_R of the d kernels stacked in Z (d, n, m), by Newton–Girard."""
    import torch
    p = [None] + [(Z ** k).sum(0) for k in range(1, R + 1)]
    e = [torch.ones_like(p[1])]
    for r in range(1, R + 1):
        acc = torch.zeros_like(p[1])
        for k in range(1, r + 1):
            acc = acc + (-1) ** (k - 1) * e[r - k] * p[k]
        e.append(acc / r)
    return e[1:]


class _AdditiveGP(Learner):
    family, field, uq, smooth = "gaussian process", "machine learning / computer experiments", True, True
    max_n = 2000
    R = 1

    def _kern(self, A, B, ell, sig):
        import torch
        Z = torch.exp(-0.5 * ((A.T[:, :, None] - B.T[:, None, :]) / ell[:, None, None]) ** 2)   # (d, n, m)
        E = _esym(Z, min(self.R, A.shape[1]))
        return sum(s * e for s, e in zip(sig, E))

    def _fit(self, U, z):
        import torch
        torch.manual_seed(self.seed)
        X = torch.tensor(U, dtype=torch.float64); y = torch.tensor(z, dtype=torch.float64)
        n, d = X.shape
        R = min(self.R, d)
        le = torch.full((d,), np.log(0.3), dtype=torch.float64, requires_grad=True)
        ls = torch.full((R,), np.log(1.0 / R), dtype=torch.float64, requires_grad=True)
        ln = torch.tensor(np.log(1e-3), dtype=torch.float64, requires_grad=True)

        def nll():
            ell = torch.exp(le.clamp(np.log(1e-2), np.log(10.0)))
            K = self._kern(X, X, ell, torch.exp(ls.clamp(-12, 5))) + (torch.exp(ln.clamp(np.log(1e-6), 0)) + 1e-8) * torch.eye(n, dtype=torch.float64)
            L = torch.linalg.cholesky(K)
            a = torch.cholesky_solve(y[:, None], L)
            return 0.5 * (y[:, None] * a).sum() + torch.log(torch.diagonal(L)).sum()

        opt = torch.optim.LBFGS([le, ls, ln], lr=0.5, max_iter=150, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            v = nll()
            v.backward()
            return v
        try:
            opt.step(closure)
        except RuntimeError:                       # Cholesky failure mid-search: keep the last good parameters
            pass
        with torch.no_grad():
            self._ell = torch.exp(le.clamp(np.log(1e-2), np.log(10.0)))
            self._sig = torch.exp(ls.clamp(-12, 5)); noise = torch.exp(ln.clamp(np.log(1e-6), 0)) + 1e-8
            K = self._kern(X, X, self._ell, self._sig) + noise * torch.eye(n, dtype=torch.float64)
            self._L = torch.linalg.cholesky(K)
            self._a = torch.cholesky_solve(y[:, None], self._L)[:, 0]
            from math import comb
            self._prior = float(sum(s * comb(d, r + 1) for r, s in enumerate(self._sig)))
        self._X = X

    def _predict(self, U):
        import torch
        with torch.no_grad():
            Ks = self._kern(torch.tensor(np.atleast_2d(U), dtype=torch.float64), self._X, self._ell, self._sig)
            return (Ks @ self._a).numpy()

    def _predict_std(self, U):
        import torch
        with torch.no_grad():
            Ks = self._kern(torch.tensor(np.atleast_2d(U), dtype=torch.float64), self._X, self._ell, self._sig)
            v = torch.cholesky_solve(Ks.T, self._L)
            var = self._prior - (Ks * v.T).sum(1)
            return np.sqrt(np.maximum(var.numpy(), 1e-12))


@register
class GPAdd1(_AdditiveGP):
    name, year, ref, R = "gp_add1", 2011, "duvenaud2011additive", 1


@register
class GPAdd2(_AdditiveGP):
    name, year, ref, R = "gp_add2", 2011, "duvenaud2011additive", 2


@register
class GPAnova(_AdditiveGP):
    name, year, ref, R = "gp_anova", 2013, "durrande2013anova", 99          # all orders (capped at d)


def _legendre(x, p):
    """Orthonormal shifted Legendre φ_1..φ_p on [0, 1] (uniform measure)."""
    from numpy.polynomial import legendre as L
    t = 2 * np.asarray(x) - 1
    return np.column_stack([np.sqrt(2 * k + 1) * L.legval(t, [0] * k + [1]) for k in range(1, p + 1)])


@register
class RSHDMR(Learner):
    """RS-HDMR (Li, Rosenthal & Rabitz 2001): f0 + Σ_i Σ_k a_ik φ_k(x_i) + Σ_{i<j} Σ_{k,l ≤ q} b_ijkl φ_k(x_i) φ_l(x_j),
    the second-order degree q = min(p, 3). The degree p ∈ {2, 3, 5} and the ridge penalty are chosen by 5-fold CV;
    second-order terms are dropped when there are fewer samples than terms × 1.5."""
    name, family, year, field, ref, smooth = "rs_hdmr", "polynomial / HDMR", 2001, "chemistry / sensitivity analysis", \
        "li2001high", True

    def _features(self, U, p):
        d = U.shape[1]; q = min(p, 3)
        F1 = [_legendre(U[:, i], p) for i in range(d)]
        cols = F1[:]
        if self._order2:
            for i in range(d):
                for j in range(i + 1, d):
                    cols.append((F1[i][:, :q, None] * F1[j][:, None, :q]).reshape(len(U), -1))
        return np.hstack(cols)

    def _fit(self, U, z):
        from sklearn.linear_model import RidgeCV
        n, d = U.shape
        best = None
        for p in (2, 3, 5):
            q = min(p, 3)
            nterms = d * p + (d * (d - 1) // 2) * q * q
            self._order2 = n >= 1.5 * nterms
            m = RidgeCV(alphas=np.logspace(-6, 2, 12), cv=min(5, n)).fit(self._features(U, p), z)
            sc = m.best_score_
            if best is None or sc > best[0]:
                best = (sc, p, self._order2, m)
        _, self._p, self._order2, self._m = best

    def _predict(self, U):
        return self._m.predict(self._features(np.atleast_2d(U), self._p))
