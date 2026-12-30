# Matrix methods: annotated lecture notes

Writing style and repo workflow: see the root [`AGENTS.md`](../AGENTS.md).

Living notes on generic matrix methods. The first chapter is Preliminary Reading (triangular solves, SPD matrices, LU and \(LDL^T\)). Chapter 1 is Cholesky factorisation. Chapter 2 is \(LDL^T\) factorisation, with the narrow-band case written out in full.

Contents
- `matrix_methods.pdf`: the compiled notes (not stored in git; attached to the GitHub release)
- `matrix_methods.tex`: main file (preamble, boxes, TikZ styles). It inputs:
  - `ch0_preliminaries.tex`: Preliminary Reading for the factorisations that follow
  - `ch1_cholesky.tex`: Chapter 1, Cholesky factorisation
  - `ch2_ldlt.tex`: Chapter 2, \(LDL^T\) factorisation
  - future chapters plug in after Chapter 2, one file per method (QR, SVD, eigensolvers, \ldots)
- `scripts/`: Python that produces every number, table and plot in the notes
  - `mm.py`: library (unblocked Crout/Banachiewicz Cholesky, blocked right-looking Cholesky, banded Cholesky, dense and banded \(LDL^T\), unrolled pentadiagonal \(LDL^T\), dense and banded forward/backward substitution, packed band storage, Whittaker pentadiagonal matrices)
  - `selftest.py`: unblocked vs blocked vs SciPy, banded vs dense, banded solve vs `cho_solve_banded`, `solveh_banded` and `numpy.linalg.solve` on pentadiagonal (\(p=2\), LAPACK `dpbsv`) and tridiagonal (\(p=1\), LAPACK `dptsv`) systems, dense and banded \(LDL^T\) against the Cholesky bridge \(L_{\mathrm{chol}}=L D^{1/2}\), worked \(4\times 4\) and \(6\times 6\) examples, triangular solves
  - `ex0_prelim.py`, `ex1_cholesky4.py`, `ex2_banded.py`, `ex3_ldlt.py`: the worked examples
  - `bench_ldlt.c`: unrolled pentadiagonal Cholesky and \(LDL^T\) kernels used by the Chapter~2 timing
  - `fig_all.py`: the four matplotlib figures
  - `texout.py`: writes tables and `\\val{...}` macros into `generated/`
  - `make_all.py`: runs everything in the correct order
- `generated/`: tables (`*.tex`) and number macros (`*_macros.tex`)
- `figures/`: matplotlib PDFs

Rebuild
```
pip install numpy scipy matplotlib
cd scripts && python3 make_all.py && cd ..
pdflatex matrix_methods.tex; pdflatex matrix_methods.tex; pdflatex matrix_methods.tex
```
(Or use `latexmk -pdf matrix_methods.tex`.) TeX Live needs: koma-script (scrreprt), amsmath/amssymb/mathtools,
tcolorbox (with the `most` library), tikz/pgf, booktabs, graphicx, hyperref, cleveref, xcolor, enumitem.
Every number in the text comes from `generated/*_macros.tex`, so rerunning the scripts and recompiling keeps text and code in sync.

Release
Push tag `matrix-methods-v1` (any tag matching `matrix-methods-v*`) to build and publish. GitHub Actions compiles these notes and attaches `matrix_methods.pdf` to a release named `Matrix methods notes <tag>`. Figures and `generated/` are already in the repository, so that build does not run the Python scripts. A manual run from the Actions tab uploads the PDF as a workflow artifact, and publishes the release when the selected ref is one of those tags.
