# SCODE

`SCODE.R` and `averageA.R` are the authors' own files, unchanged, from https://github.com/hmatsu1226/SCODE, commit d481cd8 (13 December 2019, "parameter optimization bug fix"). They were written by Hirotaka Matsumoto and are not covered by the licence of this repository; the SCODE repository does not state a licence.

If you use them, please cite

> Matsumoto H, Kiryu H, Furusawa C, Ko MSH, Ko SBH, Gouda N, Hayashi T, Nikaido I. SCODE: an efficient regulatory network inference algorithm from single-cell RNA-Seq during differentiation. Bioinformatics 33(15):2314-2321, 2017. https://doi.org/10.1093/bioinformatics/btx194

## How it was run

- z = 10 (`D`), 1,000 iterations (`I`), 6 runs averaged with `averageA.R`: the defaults of BEELINE.
- Run r uses `set.seed(seed + r)` with seed 0, set before `SCODE.R` is started.
- Input: raw mRNA counts, and the measurement time (1 h and 20 h) as pseudotime. `SCODE.R` divides the time by its maximum.
- Needs R with the package MASS.

## Reading the result

`A[i, j]` in the averaged matrix is the effect of gene j on gene i, so gene j is the regulator and gene i the target. Pairs are ranked by |A|.

## Difference from BEELINE

BEELINE downloads an earlier commit (a0512f8). In it, an accepted optimisation step was not saved, which commit d481cd8 fixes. BEELINE also reads the matrix the other way round, so that regulator and target are swapped. `../../BLRun/scodeRunner.py` corrects this.
