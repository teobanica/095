"""Tree categories and averaging.

A row is a closed walk rooted at a vertex. Crossing blocks must traverse
edges at endpoint distance at most h-2. Compare the returning-walk basis
with diagram vectors by exhaustive enumeration in small degree. For each
of h=1,2,3,infinity test the Gram pairing on the actual span over prime
fields and the denominators of N times the rational projection, as stated
in README.md. Only h>=2 has the asserted restriction on the primes.
"""
import argparse
from itertools import product, combinations
from sympy import ZZ, Rational, SparseMatrix
from sympy.polys.matrices import DomainMatrix
import numpy as np
from linalg import rank


def walks(k):
    """All rows of D_infinity(k), given by the name sequence and edge endpoints."""
    out = []
    # tree: vertices 0..; edge e joins parent[e] (as vertex) and child vertex e+1
    def rec(pos, cur, word, nedges, endpoints):
        if pos == k:
            if cur == 0:
                out.append((tuple(word), tuple(endpoints)))
            return
        # existing edges at cur
        for e in range(nedges):
            a, b = endpoints[e]
            if cur == a or cur == b:
                rec(pos + 1, b if cur == a else a, word + [e], nedges, endpoints)
        # new edge
        rec(pos + 1, nedges + 1, word + [nedges], nedges + 1, endpoints + [(cur, nedges + 1)])
    rec(0, 0, [], 0, [])
    return out


def depth_info(endpoints):
    n = len(endpoints) + 1
    adj = {v: [] for v in range(n)}
    for e, (a, b) in enumerate(endpoints):
        adj[a].append(b); adj[b].append(a)
    dist = {}
    for s in range(n):
        d = {s: 0}; q = [s]
        for x in q:
            for y in adj[x]:
                if y not in d:
                    d[y] = d[x] + 1; q.append(y)
        dist[s] = d
    return adj, dist


def edge_distance(endpoints, dist, e, f):
    a, b = endpoints[e]; c, d = endpoints[f]
    return min(dist[x][y] for x in (a, b) for y in (c, d))


def crossing_pairs(word):
    pos = {}
    for i, e in enumerate(word):
        pos.setdefault(e, []).append(i)
    res = []
    for e, f in combinations(sorted(pos), 2):
        A, B = pos[e], pos[f]
        seq = [x for _, x in sorted([(i, 0) for i in A] + [(i, 1) for i in B])]
        changes = sum(1 for i in range(len(seq) - 1) if seq[i] != seq[i + 1])
        # crossing iff cyclic pattern alternates at least a,b,a,b: >= 3 changes linearly
        if changes >= 3:
            res.append((e, f))
    return res


def in_Dh(row, h):
    word, endpoints = row
    if h == float('inf'):
        return True
    adj, dist = depth_info(endpoints)
    for e, f in crossing_pairs(word):
        if edge_distance(endpoints, dist, e, f) > h - 2:
            return False
    return True


def blocks(word):
    b = {}
    for i, e in enumerate(word):
        b.setdefault(e, []).append(i)
    return frozenset(frozenset(v) for v in b.values())


def first_difference(h):
    """Compare the missing rows with the rotations of the path in Section 10."""
    r = h + 1
    for k in range(2, 4*r, 2):
        assert all(in_Dh(row, h) for row in walks(k))
    rows = walks(4*r)
    missing = {blocks(row[0]) for row in rows if not in_Dh(row, h)}
    path = tuple(range(r))
    word = (path + path[::-1])*2
    rotations = {blocks(word[i:] + word[:i]) for i in range(len(word))}
    assert missing == rotations and len(missing) == r
    return len(rows) - r, len(rows)


def coarser(lam, pi):
    """lambda >= pi: every block of pi inside a block of lambda."""
    owner = {}
    for B in lam:
        for x in B:
            owner[x] = B
    return all(len({owner[x] for x in P}) == 1 for P in pi)


def embeddings(row, N):
    word, endpoints = row
    adj, _ = depth_info(endpoints)
    m = 1
    for v, nb in adj.items():
        children = len(nb) if v == 0 else len(nb) - 1
        top = N if v == 0 else N - 1
        for t in range(children):
            m *= top - t
    return m


def max_degree(row):
    adj, _ = depth_info(row[1])
    return max((len(v) for v in adj.values()), default=0)


# ---------- check 1: Orbit formula directly ----------
def returning(N, k):
    """Strings i in [N]^k with g(i)=1 in Z_2^{*N}, with their edge partitions."""
    res = {}
    for s in product(range(N), repeat=k):
        stack = []  # reduced word = vertex; edges labeled by (vertex prefix, letter) unordered
        edges = []
        for x in s:
            if stack and stack[-1] == x:
                stack.pop()
                edges.append(tuple(stack) + (x,))
            else:
                stack.append(x)
                edges.append(tuple(stack))
        if not stack:
            res[s] = edges
    return res


def check_lemma(N, k, rows):
    ret = returning(N, k)
    lam_of = {}
    for s, edges in ret.items():
        ids = {}
        lab = [ids.setdefault(e, len(ids)) for e in edges]
        lam_of[s] = blocks(lab)
    realizable = {blocks(r[0]) for r in rows if max_degree(r) <= N}
    assert set(lam_of.values()) == realizable, "Orbit formula: realizable rows"
    for r in rows:
        pi = blocks(r[0])
        # xi_pi support: strings constant on blocks of pi
        for s in product(range(N), repeat=k):
            const = all(len({s[x] for x in P}) == 1 for P in pi)
            lhs = 1 if const else 0
            rhs = 1 if (s in lam_of and coarser(lam_of[s], pi)) else 0
            assert lhs == rhs, ("Orbit formula", N, k, r[0], s)
    return len(realizable)


# ---------- checks 2, 3 ----------
def prime_factors(n):
    f, d = set(), 2
    while d * d <= n:
        while n % d == 0:
            f.add(d); n //= d
        d += 1
    if n > 1:
        f.add(n)
    return f


def setup(N, k, h, rows):
    real = [r for r in rows if max_degree(r) <= N]
    m = np.array([embeddings(r, N) for r in real], dtype=np.int64)
    words = np.array([row[0] for row in real])
    pis = [row[0] for row in rows if in_Dh(row, h)]
    M = np.ones((len(real), len(pis)), dtype=np.int64)
    for j, word in enumerate(pis):
        # A coarser pattern has the same letter at every visit to a block.
        first = {}
        for step, edge in enumerate(word):
            t = first.setdefault(edge, step)
            if t != step:
                M[:, j] &= words[:, t] == words[:, step]
    return m, M


def degenerate_primes(M, m, primes):
    """primes p for which the Gram form on the span of the xi_pi is degenerate mod p"""
    out = []
    for p in primes:
        Mp = M % p
        r1 = rank(Mp, p)
        # On an entire orbit space the form is already diagonal.
        if r1 == len(m):
            r2 = np.count_nonzero(m % p)
        else:
            gram = np.zeros((M.shape[1], M.shape[1]), dtype=np.int64)
            for weight, row in zip(m % p, Mp):
                if weight:
                    support = np.flatnonzero(row)
                    gram[np.ix_(support, support)] += weight
            r2 = rank(gram, p)
        if r1 != r2:
            out.append(p)
    return out


def projection_primes(N, M, m):
    """primes >= N in the denominators of N times the orthogonal projection onto the span"""
    # Let A collect the disjoint orbit indicators as columns. Then A^t A
    # is diagonal with entries m and the diagram matrix is A M. Work over
    # Q, writing D = (A^t A)^(-1). If W spans ker(M^t), then A D W spans
    # the orthogonal complement of A M within the column space of A.
    # Subtract its projection from A D A^t. Since A is an indicator
    # matrix, the entries to test are exactly those of P below, plus zeros.
    Z = DomainMatrix.from_list(M.tolist(), ZZ).to_sparse()
    W = Z.transpose().nullspace().to_Matrix().T
    D = SparseMatrix.diag(*(Rational(1, int(s)) for s in m))
    if W.cols:
        R = D * W
        P = D - R * (W.T * R).inv() * R.T
    else:
        P = D
    assert P == P.T
    return {q for x in set(P.values()) for q in prime_factors(int((N*x).q)) if q >= N}


PRIMES = (2, 3, 5, 7, 11, 13)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="include degree 12 for N=4,5")
    full = parser.parse_args().full
    for k in (2, 4, 6):
        rows = walks(k)
        for N in (2, 3):
            check_lemma(N, k, rows)
    check_lemma(3, 8, walks(8))
    print("Orbit formula checked for N=2,3 and k<=6, and for N=3, k=8", flush=True)
    for h in (1, 2):
        a, b = first_difference(h)
        print(f"h={h}, first difference at k={4*(h+1)}: {a} versus {b} rows, {b-a} rotations", flush=True)
    for k in ((2, 4, 6, 8, 10, 12) if full else (2, 4, 6, 8, 10)):
        rows = walks(k)
        for N in (4, 5, 6):
            if k == 12 and N == 6:
                continue
            for h in (1, 2, 3, float('inf')):
                m, M = setup(N, k, h, rows)
                if k == 12 and h in (2, float("inf")):
                    assert M.shape[1] == (1744 if h == 2 else 1747)
                degen = degenerate_primes(M, m, PRIMES)
                line = f"N={N} k={k} h={h}: |D_h(k)|={M.shape[1]}, Gram degenerate mod {degen}"
                if h >= 2:
                    assert all(p <= N for p in degen), (N, k, h, degen)
                if k <= 10:
                    bad = projection_primes(N, M, m)
                    line += f", primes >= N in N*projection: {sorted(bad)}"
                    if h >= 2:
                        assert not bad, (N, k, h, bad)
                print(line, flush=True)
