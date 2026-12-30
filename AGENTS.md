# Agent instructions for mynotes

This file is the durable style and workflow brief for every coding agent that writes or edits these notes. Follow this file.

## Scope your reading

Take style from this file only. Read just the section being edited and the parts the task depends on. Find labels, macros, and conventions with `grep` instead of reading whole chapters. A variant chapter may still look up the specific earlier sections and equations it builds on.

## Tone

The notes should look like notes that would come out of a tutorial or annotated lecture notes, not a scientific paper that is trying to be short and succinct.

The owner asked: write this in LaTeX, in the form of notes that a lecturer might provide. No "leave this derivation up to the reader". Things spelled out, equations with multiple worked lines. The owner also said: I know math.

The reader is mathematically fluent. Length comes from spelling out steps and explaining intuition, not from explaining basics or padding. Write like a lecturer talking a student through the board: plain, direct prose in full paragraphs, with "we" used naturally.

Example of the voice to write in:

```latex
We have a complex input \(x[n]\) and want \(M\) channels, equally spaced in frequency. Channel \(k\) is centred at \(\omega_k=2\pi k/M\) and has width \(2\pi/M\), so together the channels tile \([0,2\pi)\) exactly once.
```

The main failure mode is unnatural, AI-sounding language and tone. Formatting is secondary. A page can have subsections and still be tiring to read if every sentence is a flat restatement of a property.

## Lists and lead-ins

Pros and cons, algorithm steps, and a genuine list of cases may be bullets. Start each such item with a bold lead-in, then continue in natural explanatory sentences:

```latex
\item \textbf{Smooth everywhere.} The loss is \(C^\infty\) on the whole line, and ...
```

The bold point makes the item scannable. The sentences after it do the explaining. Do not drop the lead-in and launch straight into sentences. Do not make the lead-in a terse fragment that replaces the explanation.

The surrounding argument stays in paragraphs. Experiment results belong in prose that walks through the numbers, with a table or display where a paragraph would otherwise recite many values. A stack of `\item` lines is the wrong place for those results.

## Paragraphs and sections

Long sections must be split into `\subsection` headings that name the object or the calculation. Each paragraph should make one point, and then stop. No walls of text.

When walking through an experiment, say what we expect, then what we see, then what it means.

## Do not

- Do not write chains of short, flat declaratives that each restate a property ("Those facts are properties of \(B\) and of \(D_2\). They do not depend on how the diagonal of \(W\) was computed. The line that changes is the sample weight."). Join the thought, or explain why it is true.
- Do not list "the same \(X\), the same \(Y\), and the same \(Z\)". Name the object once and say what we are doing with it.
- Do not stack cross-references in place of an explanation. A `\ref` can point back; the sentence still has to say the thing.
- Do not announce what a script "checks", or what a result "erases". Say what we computed and what came out.
- Do not close a paragraph with a summarising verdict sentence that restates the paragraph.
- Do not add "Key takeaway", "In summary", or a `keyresult` / `caution` / `example` box that only restates the paragraph just written. A `keyresult` box is for a boxed formula or a statement the reader will refer back to.
- Do not signpost: "It is worth noting", "Crucially", "Let's dive in", "This is where X shines", "Reach for it when", "it is tempting to", "The direction is the opposite of the first guess", "The clean-sample weights tell the same story".
- Do not write punchline contrasts of the form "X, not Y" unless the reader would otherwise mix up two named objects (a Tukey window versus Tukey's biweight). State the fact in a full sentence.
- Do not use marketing or inflated adjectives: powerful, elegant, seamless, beautiful, honest, inspectable. "Robust" is allowed only as the technical term for a robust estimator.
- Do not write sentence fragments or staccato punchlines ("The square root is real work. On this record it is not the iteration.").
- Do not stack em-dashes. Prefer a comma, parentheses, or a second sentence.
- Do not use slogan headings ("the power-of-4 trap", "What the variants do", "What changes in the checklist"). Name the object or the calculation.
- Do not restate a point already made in the same section, then again in a box, then again in an example. Say it once, then point back with `\ref`.
- Do not write a changelog of what is "still" or "unchanged". Point to the earlier section and equation, then derive what changed.
- Do not open a chapter with "This chapter keeps... This chapter derives". Start with the method and why we are looking at it.
- Do not hedge with "essentially" or "either way" when a number from the scripts is available.
- Do not drop "we" and switch to an impersonal report voice.

## Content rules (every folder)

- Never write "left to the reader", "it is easy to see", or "the reader may verify". Write the derivation over multiple `align` lines. Annotate each step with `\cmt{...}`: what was done, and why.

```latex
  &= \tfrac12 x^T x - x^T b + \tfrac12 b^T(I+\lambda K)b.
  \cmt{\(K:=D_2^T D_2\); collect the quadratic terms in \(b\)}
```

- Include worked examples with small numbers. Show every arithmetic step: write the substitution with the actual numbers, then the result.
- Add figures and TikZ diagrams where they help. Include pseudocode for every pipeline or algorithm.
- Every small thing deserves a section: granular `\section` / `\subsection` headings rather than walls of text.
- Where a practical convention makes no mathematical difference (for example the \(\tfrac12\) factor on a quadratic), say so explicitly and explain why it is chosen anyway. Multiplying an entire objective by \(\tfrac12\) leaves \(\argmin J\) unchanged; we keep the factor so that differentiation drops the factor of \(2\) and the quadratic derivative is the residual itself.
- Every number quoted in the text comes from that folder's `scripts/` and `generated/`. Use `\val{...}` macros. Tables and figures are generated and checked by the scripts. After changing a number, rerun the scripts. Do not type a result by hand.

## Per-folder rules

### `anomaly-detection/`

A living book: a short intro (`ch0_intro.tex`) plus one chapter per method, appended over time. Register a new chapter in `anomaly_detection.tex` and in the folder README.

Every chapter opens with why and when to use this method (the target scenario), together with pros and cons: only 1D? slow? iterative? needs assumptions? Write the pros and cons as a list with a bold lead-in on each item.

A variant (Charbonnier as a variant of Huber) is its own chapter. It may be shorter: do not repeat shared concepts; point to the relevant earlier sections and equations with `\ref`. Any equation that changes (the loss, its derivative, the weights) must be re-derived in full. Discuss how the variant behaves on earlier topics (P-splines and `float32`, flat-top plateau anomalies).

End every chapter with a parameter-setting checklist: for each parameter, the intuition plus a calculation. Repeating earlier material there is fine. A pointer table whose cells say "Unchanged" is not a checklist.

### `matrix-methods/`

Generic matrix methods. Preliminary knowledge goes first in a "Preliminary reading" chapter, kept generic: no method-specific content until that method's chapter.

Worked examples show all steps. When a modern solver (LAPACK / SciPy) computes the method differently from the textbook loop, explain what the library actually does (`dpotrf` blocked Cholesky, `solveh_banded` dispatching to `dpbsv` or `dptsv`, and so on).

## Repo workflow

- Put each change on a branch and open a PR into `master`. Never merge. The owner merges.
- Compiled PDFs are gitignored. Never commit them. Releases are built by the per-folder GitHub workflow on tag push: `polyphase-notes-v*`, `anomaly-detection-v*`, `matrix-methods-v*`.
- LaTeX source sits in each folder. Before opening a PR, run that folder's scripts (`python3 make_all.py` from `scripts/`), then compile with `pdflatex` (three passes, or `latexmk -pdf`) until there are zero errors. Run `scripts/overfull.py` on the log and fix every overfull box wider than 3 pt.
- Commit `generated/` and `figures/` together with the `.tex` that uses them.
- If you add a folder, mention it in the root `README.md`.
