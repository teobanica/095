"""Modular rank, kernel and inverse for the small prime fields used here."""

import numpy as np


def rref(M, p):
    """Row reduced echelon form of M modulo p, and the pivot columns."""
    M = np.asarray(M, dtype=np.int64) % p
    rows, cols = M.shape
    piv, r = [], 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0:
            continue
        i = r + nz[0]
        M[[r, i]] = M[[i, r]]
        M[r] = M[r] * pow(int(M[r, c]), p - 2, p) % p
        others = np.nonzero(M[:, c])[0]
        others = others[others != r]
        if len(others):
            M[others] = (M[others] - np.outer(M[others, c], M[r])) % p
        piv.append(c)
        r += 1
    return M[:r], piv


def rank(M, p):
    return len(rref(M, p)[1])


def kernel(M, p):
    """Basis of the kernel of M, as the columns of a matrix."""
    M = np.asarray(M, dtype=np.int64) % p
    R, piv = rref(M, p)
    n = M.shape[1]
    pivset = set(piv)
    free = [c for c in range(n) if c not in pivset]
    K = np.zeros((n, len(free)), dtype=np.int64)
    for t, f in enumerate(free):
        K[f, t] = 1
    K[piv, :] = (-R[:, free]) % p
    return K


def inverse(M, p):
    n = M.shape[0]
    R, piv = rref(np.hstack([M % p, np.eye(n, dtype=np.int64)]), p)
    assert piv[:n] == list(range(n))
    return R[:, n:]
