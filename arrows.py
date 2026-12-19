"""Words in a groupoid with one object and arrow group Z.

In the examples, g denotes a generator and e denotes the identity.
First compare quotient and simple dimensions for ge and for g e^r g.
Then check the quotient recurrence for all nonempty words on g and e
of length at most four, for four pairs (N,p).
"""
from itertools import product
import numpy as np
from linalg import kernel, rank


def measure(N, word, p):
    n = len(word)
    idx = list(product(range(N), repeat=n))
    pos = {I: r for r, I in enumerate(idx)}
    rows = []
    for t in range(n - 1):
        for I in idx:
            if I[t] == I[t + 1]:
                r = np.zeros(len(idx), dtype=np.int64)
                r[pos[I]] = 1
                rows.append(r)
    for t in range(n):
        if word[t] == "e":
            groups = {}
            for I in idx:
                groups.setdefault(I[:t] + I[t + 1:], []).append(pos[I])
            for cols in groups.values():
                r = np.zeros(len(idx), dtype=np.int64)
                r[cols] = 1
                rows.append(r)
    K = kernel(np.array(rows), p) if rows else np.eye(len(idx), dtype=np.int64)
    return K.shape[1], rank((K.T @ K) % p, p)


def quotient_dimension(N, word):
    """q(v), b(v) recursion for the group Z (all neighbours composable)."""
    q, b = 1, 0
    for t, c in enumerate(word):
        d = 1 if t > 0 else 0
        b_new = q - d * b
        q_new = N * b_new - (1 if c == "e" else 0) * q
        q, b = q_new, b_new
    return q


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    dq, dl = measure(4, "ge", 3)
    assert (dq, dl) == (8, 4) and quotient_dimension(4, "ge") == 8
    print("N=4, p=3, word ge: dim Q = 8, dim L = 4")
    cr = []
    for r in range(5):
        w = "g" + "e" * r + "g"
        dq, dl = measure(4, w, 2)
        assert dq == quotient_dimension(4, w), (w, dq)
        assert dl % 4 == 0
        cr.append(dl // 4)
        print(f"N=4, p=2, word {w}: dim Q = {dq}, dim L = {dl} = 4 c_{r}", flush=True)
    assert cr == [3, 2, 6, 2, 6], cr
    assert measure(4, "geg", 2) == (20, 8)
    for N, p in ((4, 3), (5, 2), (5, 5), (6, 3)):
        for n in range(1, 5):
            for w in product("ge", repeat=n):
                w = "".join(w)
                assert measure(N, w, p)[0] == quotient_dimension(N, w), (N, p, w)
    print("Quotient dimensions agree for all 30 words of lengths 1 to 4 on {g,e}, (N,p) = (4,3), (5,2), (5,5), (6,3)")
