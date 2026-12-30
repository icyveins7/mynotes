# Anomaly detection: annotated lecture notes

Writing style and repo workflow: see the root [`AGENTS.md`](../AGENTS.md).

Living notes on non-ML anomaly detection for 1D signals. Each chapter covers one method. Chapter 1 is the problem statement. Chapter 2 is Huber IRLS robust Whittaker smoothing for background removal, including a comparison with moving-average and running-median backgrounds, two overlapping Gaussian bumps, flat-top plateau anomalies, the height-versus-width scaling of a plateau bow, and a P-spline rescue for `float32` solvers. Chapter 3 is Charbonnier / Pseudo-Huber IRLS: the same smoother with a smooth, strictly convex loss.

Contents
- `anomaly_detection.pdf`: the compiled notes (not stored in git; attached to the GitHub release)
- `anomaly_detection.tex`: main file (preamble, boxes, TikZ styles). It inputs:
  - `ch0_intro.tex`: problem statement and chapter format
  - `ch1_huber_irls.tex`: Chapter 2, Huber IRLS / robust Whittaker smoothing, moving-average and running-median backgrounds, plateau anomalies including height scaling and edge-lobe failures, and P-splines
  - `ch2_charbonnier.tex`: Chapter 3, Charbonnier / Pseudo-Huber IRLS, the 95% tuning constant, and the same plateau and P-spline experiments with the smooth weight
  - future chapters plug in after Chapter 3, one file per method
- `scripts/`: Python that produces every number, table and plot in the notes
  - `ad.py`: library (second differences, banded pentadiagonal solve, Whittaker smoother, Huber/Tukey IRLS, MAD scale, multi-scale chi-squared scores, B-splines and P-splines)
  - `selftest.py`: banded vs dense solve, length-4 example, MAD accuracy, weight formulae, B-spline and P-spline checks
  - `signal.py`: the realistic 1D record used by Example 2 and the figures
  - `ex1_length4.py`, `ex2_realistic.py`, `ex3_pspline.py`, `ex4_plateau.py`, `ex5_plateau_height.py`, `ex6_charbonnier.py`, `ex7_cheap_filters.py`: the worked examples and the `float32` / plateau / Pseudo-Huber / cheap-filter experiments
  - `fig_all.py`: the original four matplotlib figures; the P-spline, plateau and cheap-filter figures are written by `ex3_pspline.py`, `ex4_plateau.py`, `ex5_plateau_height.py` and `ex7_cheap_filters.py`
  - `texout.py`: writes tables and `\\val{...}` macros into `generated/`
  - `make_all.py`: runs everything in the correct order
- `generated/`: tables (`*.tex`), number macros (`*_macros.tex`), example arrays (`*.npz`)
- `figures/`: matplotlib PDFs

Rebuild
```
pip install numpy scipy matplotlib
cd scripts && python3 make_all.py && cd ..
pdflatex anomaly_detection.tex; pdflatex anomaly_detection.tex; pdflatex anomaly_detection.tex
```
(Or use `latexmk -pdf anomaly_detection.tex`.) TeX Live needs: koma-script (scrreprt), amsmath/amssymb/mathtools,
tcolorbox (with the `most` library), tikz/pgf, booktabs, graphicx, hyperref, cleveref, xcolor, enumitem.
Every number in the text comes from `generated/*_macros.tex`, so rerunning the scripts and recompiling keeps text and code in sync.

Release
Push tag `anomaly-detection-v1` (any tag matching `anomaly-detection-v*`) to build and publish. GitHub Actions compiles these notes and attaches `anomaly_detection.pdf` to a release named `Anomaly detection notes <tag>`. Figures and `generated/` are already in the repository, so that build does not run the Python scripts. A manual run from the Actions tab uploads the PDF as a workflow artifact, and publishes the release when the selected ref is one of those tags.
