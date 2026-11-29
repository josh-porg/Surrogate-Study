"""Compression of an upscaling grid (E7 compression sub-study, run inside E8n): a tensor of model values on a uniform
grid of m nodes per axis, compressed by TT-SVD (Oseledets 2011) or truncated HOSVD / Tucker (De Lathauwer et al.
2000), and evaluated anywhere by local cubic (4-point Lagrange) interpolation contracted through the factors.

Evaluation cost per point: full grid O(4^d); TT O(d·4·r²); Tucker O(d·4·r + r^d). Storage: m^d; d·m·r²; d·m·r + r^d.
"""
from __future__ import annotations

import numpy as np


def _cubic_weights(x, m):
    """(len(x), m) sparse-in-practice weights of 4-point Lagrange interpolation on the uniform grid linspace(0, 1, m)."""
    x = np.clip(np.asarray(x, float), 0, 1) * (m - 1)
    i0 = np.clip(np.floor(x).astype(int) - 1, 0, m - 4)
    W = np.zeros((len(x), m))
    t = x - i0                                                    # position within the 4-node stencil, in [0, 3]
    nodes = np.arange(4.0)
    for k in range(4):
        others = [j for j in range(4) if j != k]
        w = np.ones(len(x))
        for j in others:
            w *= (t - nodes[j]) / (nodes[k] - nodes[j])
        W[np.arange(len(x)), i0 + k] = w
    return W


def full_eval(G, U):
    """Evaluate the uncompressed grid (the reference): contract the d weight matrices one axis at a time."""
    d, m = G.ndim, G.shape[0]
    T = None
    for j in range(d):
        W = _cubic_weights(U[:, j], m)
        T = np.tensordot(W, G, axes=([1], [0])) if T is None else np.einsum("nj,nj...->n...", W, T)
    return T


def tt_svd(G, rmax):
    """TT-SVD with rank cap rmax: cores of shape (r_{k-1}, m, r_k)."""
    d, m = G.ndim, G.shape[0]
    cores, r_prev, C = [], 1, G.reshape(1, -1)
    for k in range(d - 1):
        C = C.reshape(r_prev * m, -1)
        Uu, s, Vt = np.linalg.svd(C, full_matrices=False)
        r = min(rmax, len(s))
        cores.append(Uu[:, :r].reshape(r_prev, m, r))
        C = s[:r, None] * Vt[:r]
        r_prev = r
    cores.append(C.reshape(r_prev, m, 1))
    return cores


def tt_eval(cores, U):
    m = cores[0].shape[1]
    v = np.ones((len(U), 1))
    for j, G in enumerate(cores):
        W = _cubic_weights(U[:, j], m)                            # (n, m)
        v = np.einsum("na,amb,nm->nb", v, G, W)
    return v[:, 0]


def hosvd(G, rmax):
    """Truncated HOSVD: factor matrices (m × r) per axis and a core of shape (r, ..., r)."""
    d = G.ndim
    F = []
    for j in range(d):
        Gj = np.moveaxis(G, j, 0).reshape(G.shape[j], -1)
        Uu = np.linalg.svd(Gj, full_matrices=False)[0]
        F.append(Uu[:, :min(rmax, Uu.shape[1])])
    core = G
    for j in range(d):
        core = np.moveaxis(np.tensordot(F[j].T, np.moveaxis(core, j, 0), axes=1), 0, j)
    return F, core


def hosvd_eval(F, core, U):
    T = None
    for j in range(len(F)):
        w = _cubic_weights(U[:, j], F[j].shape[0]) @ F[j]        # (n, r_j)
        T = np.tensordot(w, core, axes=([1], [0])) if T is None else np.einsum("nj,nj...->n...", w, T)
    return T


def storage(kind, obj):
    if kind == "full":
        return obj.size
    if kind == "tt":
        return sum(c.size for c in obj)
    F, core = obj
    return sum(f.size for f in F) + core.size
