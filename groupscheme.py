"""Fixed tensors for the group schemes O_N and B_N in characteristic 2.

Reduce the entries of the tensor action modulo a Groebner basis of the
relations g^t g = 1, together with g xi = xi in the stabilizer case.
Compare the kernel of the resulting invariance equations with the pairing
or partial pairing span. Use --full to add N=4, degrees 1 through 3.
"""
from itertools import product
import numpy as np
from sympy import symbols, groebner, Poly
from linalg import kernel, rank
from bistochastic import partial_pairings, vectors

N = 3
g, gens = None, None


def setup(n):
    global N, g, gens
    N = n
    g = [[symbols(f"g{i}{j}") for j in range(N)] for i in range(N)]
    gens = [g[i][j] for i in range(N) for j in range(N)]


def coordinate_ring(stabilizer):
    rel = []
    for a in range(N):
        for b in range(a, N):
            rel.append(sum(g[i][a] * g[i][b] for i in range(N)) - (1 if a == b else 0))
    if stabilizer:
        for i in range(N):
            rel.append(sum(g[i][j] for j in range(N)) - 1)
    return groebner(rel, *gens, modulus=2, order="grevlex")


def fixed_dimension(G, k):
    words = list(product(range(N), repeat=k))
    pos = {w: n for n, w in enumerate(words)}
    rows = {}
    cache = {}
    for I in words:
        for J in words:
            key = tuple(sorted(zip(I, J)))
            if key not in cache:
                m = 1
                for i, j in zip(I, J):
                    m *= g[i][j]
                _, r = G.reduce(m)
                cache[key] = Poly(r, *gens, modulus=2).terms()
            for mon, c in cache[key]:
                if c % 2:
                    rows.setdefault((I, mon), set()).symmetric_difference_update({pos[J]})
        rows.setdefault((I, (0,) * len(gens)), set()).symmetric_difference_update({pos[I]})
    M = np.zeros((len(rows), len(words)), dtype=np.int64)
    for r, cols in enumerate(rows.values()):
        for c in cols:
            M[r, c] = 1
    K = kernel(M, 2)
    return K.shape[1], K


def pairing_vectors(k):
    rows = [v for v, pi in zip(vectors(N, k), partial_pairings(k)) if all(len(b) == 2 for b in pi)]
    return np.array(rows, dtype=np.int64) if rows else np.zeros((0, N ** k), dtype=np.int64)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="include N=4")
    cases = ((3, 5), (4, 3)) if parser.parse_args().full else ((3, 5),)
    for n, top in cases:
        setup(n)
        for name, stab in ((f"O_{n}", False), (f"B_{n}", True)):
            G = coordinate_ring(stab)
            for k in range(1, top + 1):
                dim, K = fixed_dimension(G, k)
                V = vectors(N, k) if stab else pairing_vectors(k)
                V = np.array(V, dtype=np.int64).reshape(-1, N ** k)
                span = rank(V % 2, 2) if len(V) else 0
                both = rank(np.vstack([V % 2, K.T % 2]) % 2, 2) if len(V) else dim
                assert dim == span == both, (name, k, dim, span, both)
                print(f"{name} over F_2, k={k}: fixed space of the group scheme has dimension {dim}, "
                      f"equal to the span of the {'partial pairings' if stab else 'pairings'}", flush=True)
