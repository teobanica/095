"""Free pairings and singletons over finite fields.

Compute Q_w as the quotient by insertions of singletons and cups at
allowed places. The simple dimension is the rank of the dot product
on the orthogonal complement of those insertions. Check both quantities
against the recursions and digit formulas. Finally test the coordinate
identity separating a tensor for C_3^+ from all the prescribed diagrams.
"""
from itertools import product
import numpy as np
from linalg import kernel, rank, inverse


def dual(a, b, unitary):
    return (a != b) if unitary else True


def K_basis(N, w, singletons, unitary, p):
    n = len(w)
    rows = []
    idx = list(product(range(N), repeat=n))
    pos = {I: r for r, I in enumerate(idx)}
    if singletons:
        for t in range(n):
            groups = {}
            for I in idx:
                groups.setdefault(I[:t] + I[t + 1:], []).append(pos[I])
            for cols in groups.values():
                r = np.zeros(len(idx), dtype=np.int64)
                r[cols] = 1
                rows.append(r)
    for t in range(n - 1):
        if dual(w[t], w[t + 1], unitary):
            groups = {}
            for I in idx:
                if I[t] == I[t + 1]:
                    groups.setdefault(I[:t] + I[t + 2:], []).append(pos[I])
            for cols in groups.values():
                r = np.zeros(len(idx), dtype=np.int64)
                r[cols] = 1
                rows.append(r)
    if not rows:
        return np.eye(len(idx), dtype=np.int64)
    return kernel(np.array(rows), p)


def U(j, x):
    a, b = 1, x
    if j == 0:
        return 1
    for _ in range(j - 1):
        a, b = b, x * b - a
    return b


def C(j, x):
    a, b = 2, x
    if j == 0:
        return 2
    for _ in range(j - 1):
        a, b = b, x * b - a
    return b


def predicted(N, w, singletons, unitary, p):
    eps = 1 if singletons else 0
    d = N - eps
    b = N if eps == 0 else (N - 1 if N % p else N - 2)
    # quotient dimension recurrence
    q = {(): 1}
    for n in range(1, len(w) + 1):
        v = tuple(w[:n]); z = v[:-1]
        val = d * q[z]
        if len(z) >= 1 and dual(z[-1], v[-1], unitary):
            val -= q[z[:-1]]
        q[v] = val
    # pieces
    pieces, cur = [], 1
    for t in range(1, len(w)):
        if dual(w[t - 1], w[t], unitary):
            cur += 1
        else:
            pieces.append(cur); cur = 1
    pieces.append(cur)
    l = next(j for j in range(2, 10 ** 6) if U(j - 1, b) % p == 0)
    dimL = 1
    for m in pieces:
        digits, rest = [m % l], m // l
        while rest:
            digits.append(rest % p); rest //= p
        pis = [1] + [l * p ** i for i in range(len(digits) - 1)]
        for a, pi in zip(digits, pis):
            dimL *= U(a, C(pi, b))
    return q[tuple(w)], dimL


def measured(N, w, singletons, unitary, p):
    K = K_basis(N, w, singletons, unitary, p)
    dimK = K.shape[1]
    G = (K.T @ K) % p
    return dimK, rank(G, p)


def check_coordinate_identity():
    """C_3^+ over F_3, word ++++----, basis xi, z, lambda."""
    p = 3
    xi, z, lam = np.array([1, 1, 1]), np.array([1, 2, 0]), np.array([1, 1, 2])
    assert lam.sum() % p == 1 and (lam @ lam) % p == 0 and (z @ xi) % p == 0 and (z @ lam) % p == 0
    g = int(z @ z % p)
    B = np.array([xi, z, lam]).T % p
    # dual basis rows: inverse of B mod 3
    Binv = inverse(B, p)
    dxi, dz, dl = Binv
    w = "++++----"
    k = len(w)
    # noncrossing partitions into pairs of opposite colors and singletons
    def ncpp(points):
        if not points:
            yield []
            return
        a, rest = points[0], points[1:]
        for s in ncpp(rest):
            yield [(a,)] + s
        for i, b in enumerate(rest):
            if w[a] != w[b]:
                inside, outside = rest[:i], rest[i + 1:]
                for s1 in ncpp(inside):
                    for s2 in ncpp(outside):
                        yield [(a, b)] + s1 + s2
    diagrams = list(ncpp(list(range(k))))
    assert len(diagrams) == 70
    def diagram_value(pi, funcs):
        total = 1
        for blk in pi:
            if len(blk) == 1:
                total *= int(funcs[blk[0]].sum())
            else:
                total *= int(funcs[blk[0]] @ funcs[blk[1]])
        return total % p
    def f(d):
        return [d.get(t, dxi) for t in range(k)]
    L1 = {0: dl, 2: dz, 5: dz}
    R1 = {0: dz, 2: dz, 5: dz, 6: dz}
    R2 = {0: dz, 2: dz, 5: dz, 7: dz}
    for pi in diagrams:
        lhs = diagram_value(pi, f(L1))
        rhs = g * (diagram_value(pi, f(R1)) + diagram_value(pi, f(R2)))
        assert (lhs - rhs) % p == 0, pi
    # the tensor T = D12 D34 D57 D68, D = z(x)xi - xi(x)z, positions 0-based
    def T_value(funcs):
        total = 1
        for a, b in ((0, 1), (2, 3), (4, 6), (5, 7)):
            total *= int((funcs[a] @ z) * (funcs[b] @ xi) - (funcs[a] @ xi) * (funcs[b] @ z))
        return total % p
    lhs, rhs = T_value(f(L1)), g * (T_value(f(R1)) + T_value(f(R2))) % p
    assert lhs == 0 and rhs % p == (-g) % p
    return len(diagrams)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    table = {"+-+-": (55, 2), "+-++": (63, 8), "+--+": (64, 4), "+---": (72, 8), "++++": (81, 16)}
    for w, (q, l) in table.items():
        dimK, dimL = measured(4, w, True, True, 2)
        assert (dimK, dimL) == (q, l) == predicted(4, w, True, True, 2), (w, dimK, dimL)
    print("C_4^+ in characteristic 2: the table of simple and quotient dimensions is confirmed")
    count = 0
    for N, p in ((4, 2), (4, 3), (5, 2), (5, 5), (6, 3), (6, 2)):
        for singletons in (False, True):
            for unitary in (False, True):
                for n in range(1, 5 if N < 6 else 4):
                    for w in product("+-", repeat=n) if unitary else [("x",) * n]:
                        if unitary and w[0] == "-":
                            continue
                        got = measured(N, w, singletons, unitary, p)
                        exp = predicted(N, w, singletons, unitary, p)
                        assert got == exp, (N, p, singletons, unitary, w, got, exp)
                        count += 1
    assert count == 192
    print(f"Quotient and simple dimensions: {count} cases agree (N = 4, 5, 6, p = 2, 3, 5, all 4 families)")
    n = check_coordinate_identity()
    print(f"C_3^+ in characteristic 3: the identity holds on all {n} noncrossing diagrams, and fails for T")
