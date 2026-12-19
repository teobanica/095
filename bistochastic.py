"""Partial pairings for B_N in characteristic 2.

Compare the rank in characteristic 2 with the number of standard tableaux
with at most N rows, computed by the hook length formula. Compute the rank
over Q by exact integer elimination and compare with characteristics 3
and 5. The first rank drop in characteristic 2 is by one in degree N+1.
"""
from itertools import product
from math import factorial
import numpy as np
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix
from linalg import rank


def partial_pairings(k):
    def rec(rest):
        if not rest:
            yield []
            return
        a, rest2 = rest[0], rest[1:]
        for p in rec(rest2):
            yield [(a,)] + p
        for i, b in enumerate(rest2):
            for p in rec(rest2[:i] + rest2[i + 1:]):
                yield [(a, b)] + p
    return list(rec(list(range(k))))


def vectors(N, k):
    pis = partial_pairings(k)
    V = np.zeros((len(pis), N ** k), dtype=np.int64)
    for r, pi in enumerate(pis):
        for vals in product(range(N), repeat=len(pi)):
            idx = [0] * k
            for blk, v in zip(pi, vals):
                for x in blk:
                    idx[x] = v
            V[r, np.ravel_multi_index(idx, (N,) * k)] = 1
    return V


def orbit_vectors(N, k):
    """Keep one column per equality pattern. Identical columns have no effect on rank."""
    def representatives(prefix, used):
        if len(prefix) == k:
            yield prefix
            return
        for x in range(min(used + 1, N)):
            yield from representatives(prefix + (x,), max(used, x + 1))

    reps = list(representatives((), 0))
    return np.array([[all(w[block[0]] == w[block[-1]] for block in pi)
                      for w in reps] for pi in partial_pairings(k)], dtype=np.int64)


def partitions(n, maxpart=None):
    if maxpart is None:
        maxpart = n
    if n == 0:
        yield []
        return
    for first in range(min(n, maxpart), 0, -1):
        for rest in partitions(n - first, first):
            yield [first] + rest


def syt(shape):
    n = sum(shape)
    hooks = 1
    conj = [sum(1 for r in shape if r > j) for j in range(shape[0])] if shape else []
    for i, r in enumerate(shape):
        for j in range(r):
            hooks *= (r - j - 1) + (conj[j] - i - 1) + 1
    return factorial(n) // hooks


def involution_count(k, N):
    return sum(syt(l) for l in partitions(k) if len(l) <= N)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    for N in (3, 4):
        for k in range(1, 8):
            V = orbit_vectors(N, k)
            r2, r3, r5 = rank(V % 2, 2), rank(V % 3, 3), rank(V % 5, 5)
            rQ = DomainMatrix.from_list(V.tolist(), ZZ).to_sparse().rank()
            assert r3 == r5 == rQ, (N, k, r3, r5, rQ)
            expected = involution_count(k, N)
            assert r2 == expected, (N, k, r2, expected)
            if k <= N:
                assert r2 == r3 == r5 == len(V)
            if k == N + 1:
                assert r3 == r5 == len(V) and r2 == len(V) - 1
            print(f"N={N} k={k}: {len(V)} partial pairings, rank mod 2 = {r2} = tableaux count, rank mod 3, 5 and over Q = {r3}")
