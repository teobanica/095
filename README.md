# Reconstruction and cosemisimplicity for easy quantum groups

Astra 6.3 and Lynx 2.2

These seven programs reproduce finite examples and check the formulas in
the paper. The proofs are independent of these calculations. Claude supplied
the checks for the group schemes, partial pairings, free families, arrows
and trees, together with the linear algebra routines. The two other programs
compute ranks with prescribed neighbors and moments on overlapping subtrees.

## Running the programs

Use Python 3.10 or later, NumPy and SymPy. The recorded runs used Python
3.12.16, NumPy 2.3.5 and SymPy 1.14.0. Install the dependencies in the
Python environment of your choice with `python3 -m pip install numpy sympy`.
Keep all files together and run the following commands in this directory.

```sh
python3 -B groupscheme.py
python3 -B bistochastic.py
python3 -B freesingletons.py
python3 -B arrows.py
python3 -B neighbors.py
python3 -B trees.py
python3 -B overlap.py
```

Each program prints its results and stops on a failed assertion. The file
with the same stem and the extension `.txt` contains the expected output
of the default run. For example, on a Mac or Linux machine, run
`python3 -B trees.py | diff -u trees.txt -` to compare the output.
The helper `linalg.py` supplies row reduction, kernels, ranks and matrix
inversion over the small prime fields used in the checks.

## Scope of the checks

| Program | Section | Calculation |
| --- | --- | --- |
| `groupscheme.py` | 2 | Reduce the tensor equations modulo the defining ideal over F_2 by Groebner bases. Compare the fixed spaces of O_3 and B_3 with the pairing and partial pairing spans in degrees 1 through 5. |
| `bistochastic.py` | 2 | Compute partial pairing ranks over Q and in characteristics 2, 3 and 5 for N = 3, 4 in degrees 1 through 7. Check the tableaux count and the first drop in rank modulo 2. |
| `freesingletons.py` | 4 | Check quotient and simple dimensions in 192 cases covering the four free families, the C_4^+ table in characteristic 2, and the coordinate identity for all 70 allowed diagrams and the exceptional tensor for C_3^+ in characteristic 3. |
| `arrows.py` | 6, 7 | Check the quotient recurrence for the 30 nonempty words of length at most 4 on the letters g and e of the group Z, for four pairs (N,p). Compute the dimensions for ge and for g e^r g with r from 0 to 4. |
| `neighbors.py` | 7 | Compare direct ranks with the digit formulas for the three sequences a_r, b_r and c_r in 46 cases, including p dividing N. |
| `trees.py` | 10, 11 | Check the returning walk expansion at N = 2, 3 in even degrees 2 through 6 and at N = 3 in degree 8. Check the first missing rows at heights 1 and 2 as rotations of a path. Test the Gram form and projection for N = 4, 5, 6 in even degrees 2 through 10, at heights 1, 2, 3 and infinity. |
| `overlap.py` | 11 | Compute the alternating moment on two stars sharing an edge by centering over the prescribed edge color. Check every entry at N = 4, 5, 6, 7 and the conditioned sums at p = N = 5, 7. |

## Longer runs

The following options add the indicated cases. The extra lines are outside
the default output files.

```sh
python3 -B groupscheme.py --full
python3 -B trees.py --full
```

The first command adds O_4 and B_4 in characteristic 2 in degrees 1 through
3. The second adds the degree 12 Gram tests at N = 4, 5. The projection calculations stop at degree 10 in either mode.
These options can take several minutes.

## Arithmetic

In `bistochastic.py` columns with the same equality pattern coincide, so we
retain one representative per pattern. SymPy computes the rational rank of
the resulting integer matrix exactly. In `neighbors.py` the polynomial
evaluations use integer pairs representing a + b*d with d^2 = N.

In `trees.py` the Gram test compares the rank of the diagram matrix with
the rank of its weighted Gram matrix over the primes 2, 3, 5, 7, 11 and 13.
The weight of a returning walk pattern is its number of embeddings. The
calculation of the rational projection uses an exact nullspace over the
integers to compute the orthogonal complement inside the orbit span. The
program then factors the denominators of the entries multiplied by N and
lists all prime factors at least N. The denominator test has no cutoff on
the primes. Height 1 is included for comparison with the cases h >= 2.
