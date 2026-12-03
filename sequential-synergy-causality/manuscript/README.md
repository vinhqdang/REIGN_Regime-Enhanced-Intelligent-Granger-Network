# ANTE manuscript (revision) — Discover Applied Mathematics

**Status:** first revision submitted 23 October 2026; decision on 3 December 2026: minor revision (Reviewer 1 recommends acceptance). Second revision (`main.tex`, `response_round2.tex/.pdf`) prepared; deadline 8 December 2026. Submission ID 7d12c900-4ad8-499d-aff6-602fc39f5a1e.

Revised manuscript for Paper 2 (ANTE), prepared with the Springer Nature `sn-jnl`
LaTeX template (author-year `sn-mathphys-ay` references), together with the
point-by-point response to the editor and reviewers.

## Contents

| File | Purpose |
|------|---------|
| `main.tex` | Revised manuscript (single self-contained source) |
| `main.pdf` | Compiled revised manuscript |
| `response_to_reviewers.tex` / `.pdf` | Point-by-point response letter |
| `sn-bibliography.bib`, `main.bbl` | Bibliography |
| `sn-jnl.cls`, `sn-mathphys-ay.bst`, `bst/` | Springer class and style files |
| `figures/` | Figures (`fig_*.png` are drawn from the saved results by `experiments/revision/make_paper_figures.py`) |
| `cover_letter_round3.tex/.pdf` | Cover letter for the second revision; `cover_letter.tex` is the first-submission letter (superseded) |

## Build

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

## Where the numbers come from

Every number and figure in the manuscript is produced by a script in
`../experiments/revision/` (results in `../experiments/revision/results/`).
`../src/ante_v2.py` is the revised test (truncated-loss score with a predictable bound,
exclusion processes and the time-uniform average-synergy bound).

## Structure

Introduction and scope of claims → related work and positioning → setup (interventional and
predictive nulls) → Part A: interventional ANTE → Part B: predictive ANTE-SG (null as a
comparison of two forecasters, exactly valid truncated-loss score, isolation analysis, exclusion,
multiplicity, table of guarantees) → experiments (validity and stress tests, correlated
sources and nonlinear alternatives, benchmark, positive controls, a fully specified financial
search with placebo calibration) → discussion → declarations → appendices (proofs, bounds table).
