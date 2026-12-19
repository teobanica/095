"""Direct bilinear ranks on the array spaces of Section 7, compared with digits."""
from itertools import product
import numpy as np


def eliminate(matrix, p):
    """Reduced row echelon form without zero rows, and its pivot positions."""
    a = matrix.copy() % p
    pivots = []
    for j in range(a.shape[1]):
        k = len(pivots)
        options = np.flatnonzero(a[k:, j])
        if not len(options):
            continue
        row = k + options[0]
        a[[k, row]] = a[[row, k]]
        a[k] = (a[k] * pow(int(a[k, j]), -1, p)) % p
        factors = a[:, j].copy()
        factors[k] = 0
        a = (a - factors[:, None] * a[k:k+1]) % p
        pivots.append(j)
    return a[:len(pivots)], pivots


def rank(n, p, r, left=0, right=-1):
    """-1 and -2 stand for absent boundary conditions."""
    allowed = [w for w in product(range(n), repeat=r)
               if all(a != b for a, b in zip((left,)+w, w+(right,)))]
    rows = {}
    terms = []
    for k, w in enumerate(allowed):
        for i in range(r):
            key = i, w[:i] + w[i+1:]
            terms.append((rows.setdefault(key, len(rows)), k))
    mat = np.zeros((len(rows), len(allowed)), dtype=np.int64)
    for i, j in terms:
        mat[i, j] = 1
    mat, pivots = eliminate(mat, p)
    free = np.setdiff1d(np.arange(len(allowed)), np.array(pivots, dtype=int))
    kernel = np.eye(len(allowed), dtype=np.int64)[free]
    kernel[:, pivots] = -mat[:, free].T
    return len(eliminate(kernel @ kernel.T, p)[1])


def digits(n, p, maximum):
    """Compute at d^2=n exactly. Entries are pairs a+b*d, even for square n."""
    def mul(x, y):
        a, b = x
        c, e = y
        return (a*c + n*b*e, a*e + b*c)

    def sub(x, y):
        return x[0]-y[0], x[1]-y[1]

    def cheb(x, k):
        a, b = (1, 0), x
        for _ in range(k):
            a, b = b, sub(mul(x, b), a)
        return a

    d = (0, 1)
    ell = 2
    if n % p:
        while any(t % p for t in cheb(d, ell-1)):
            ell += 1
    for degree in range(maximum+1):
        m, place, value = degree, 1, (1, 0)
        while m:
            base = ell if place == 1 else p
            x = d if place == 1 else sub(cheb(d, place), cheb(d, place-2))
            value = mul(value, cheb(x, m % base))
            m //= base
            place *= base
        assert value[1-degree % 2] == 0
        yield value[degree % 2]


def main():
    cases = [(4, 2, 5), (5, 5, 4), (6, 3, 3), (6, 2, 3), (4, 3, 5),
             (5, 2, 4), (5, 3, 3), (5, 7, 3), (6, 5, 3), (7, 2, 3)]
    print("N p r a_r b_r c_r")
    for n, p, limit in cases:
        values = list(digits(n, p, 2*limit + 2))
        for r in range(limit+1):
            a = rank(n, p, r, left=-2)
            b = rank(n, p, r)
            c = rank(n, p, r, right=0) + (n-1)*rank(n, p, r, right=1)
            expected = values[2*r+2]
            if n % p == 0 and (r+1) % p:
                expected += values[2*r]
            assert (a, b, c) == (values[2*r], values[2*r+1], expected)
            print(n, p, r, a, b, c)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    main()
