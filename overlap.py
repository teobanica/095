"""Two stars with a shared edge. Use exact arithmetic throughout."""
from fractions import Fraction
from itertools import product
from functools import lru_cache


@lru_cache(None)
def moment(n, word):
    """Free product of two uniform partitions of unity on n choices.
    First multiply neighbors in one algebra. If the word alternates,
    use the vanishing centered alternating moment recursively.
    """
    if not word:
        return Fraction(1)
    for k in range(len(word) - 1):
        if word[k][0] == word[k+1][0]:
            if word[k] != word[k+1]:
                return Fraction()
            return moment(n, word[:k] + word[k+1:])
    a = Fraction(1, n)
    result = Fraction()
    for mask in range((1 << len(word)) - 1):
        sub = tuple(x for k, x in enumerate(word) if mask & (1 << k))
        result -= (-a)**(len(word) - len(sub)) * moment(n, sub)
    return result


def main():
    for N in [4, 5, 6, 7]:
        n = N-1
        a = Fraction(1, n)
        total = Fraction()
        entries = set()
        for i,j,k,l in product(range(n), repeat=4):
            value = moment(n, ((0,i), (1,j), (0,k), (1,l)))
            assert value == a**3*((i == k) + (j == l)) - a**4
            entries.add(value)
            total += value
        assert total == 1
        print("N =", N, " conditioned entries", *(str(x) for x in sorted(entries)))
        if N in [5,7]:
            assert all(x.denominator % N for x in entries)
            assert any((x/N).denominator % N == 0 for x in entries)
            print("conditioned sum modulo", N, "=", sum(
                (a**3*((i==k)+(j==l))-a**4).numerator *
                pow((a**3*((i==k)+(j==l))-a**4).denominator,-1,N)
                for i,j,k,l in product(range(n), repeat=4)) % N)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    main()
