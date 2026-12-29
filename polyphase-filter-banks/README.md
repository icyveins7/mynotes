# Polyphase filter banks: annotated lecture notes

Writing style and repo workflow: see the root [`AGENTS.md`](../AGENTS.md).

Contents
- `polyphase_notes.pdf`: the compiled notes (not stored in git; attached to the GitHub release)
- `polyphase_notes.tex`: main file (preamble, boxes, TikZ styles). It inputs:
  - `sec0_intro.tex`
  - `sec1_dft1d.tex` + `sec1b_example.tex`: 1D polyphase DFT bank
  - `sec2_dft2d.tex` + `sec2b_example.tex`: 2D separable complex bank
  - `sec3_cmfb.tex` + `sec3b_mdct.tex` + `sec3c_example.tex`: cosine-modulated bank, MDCT, DCT-IV via FFT
  - `sec4_summary.tex`: comparison, cheat sheet, references
- `scripts/`: Python that produces every number, table and plot in the notes
  - `fb.py`: library with naive and fast implementations of all the banks (1D/2D DFT bank, cosine-modulated/MDCT bank, DCT-IV via FFT)
  - `selftest.py`: equivalence and perfect-reconstruction checks (fast vs naive, about 1e-15)
  - `ex1_dft1d.py`, `ex2_dft2d.py`, `ex3_cmfb.py`: the worked M=4 examples of sections 1, 2 and 3
  - `fig_misc.py`: the other matplotlib figures
  - `texout.py`: writes tables and `\\val{...}` macros into `generated/`
  - `make_all.py`: runs everything in the correct order
- `generated/`: tables (`*.tex`), number macros (`*_macros.tex`), test image and prototype (`*.npy`)
- `figures/`: matplotlib PDFs. Block diagrams are TikZ, inside the .tex files.

Rebuild
```
pip install numpy scipy matplotlib
cd scripts && python3 make_all.py && cd ..
pdflatex polyphase_notes.tex; pdflatex polyphase_notes.tex; pdflatex polyphase_notes.tex
```
(Or use `latexmk -pdf polyphase_notes.tex`.) TeX Live needs: koma-script (scrartcl), amsmath/amssymb/mathtools,
tcolorbox (with the `most` library), tikz/pgf, booktabs, graphicx, hyperref, cleveref, xcolor, enumitem.
Every number in the text comes from `generated/*_macros.tex`, so rerunning the scripts and recompiling keeps text and code in sync.

Release
Push tag `polyphase-notes-v1` (any tag matching `polyphase-notes-v*`) to build and publish. GitHub Actions compiles these notes and attaches `polyphase_notes.pdf` to a release named `Polyphase filter bank notes <tag>`. Figures and `generated/` are already in the repository, so that build does not run the Python scripts. A manual run from the Actions tab uploads the PDF as a workflow artifact, and publishes the release when the selected ref is one of those tags.
