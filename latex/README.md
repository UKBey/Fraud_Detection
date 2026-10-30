# Design report (SWE401)

The instructor's English template has been filled with the implemented project,
recorded experiment results, a system diagram, mathematical definitions and
primary references. The supplied margins and six main sections are retained.
A preface was added to match the report instructions supplied by the team.

Confirmed cover information:

- B211202551 -- Ukbe Taha Şahinkaya
- B221202061 -- Türkbey Yozçu
- B221202063 -- Yiğit Şeker
- Supervisor: Prof. Dr. Devrim AKGÜN
- SWE401, 2026--2027 Fall Semester

The current title, **Financial Fraud Detection and Risk Scoring**, is a working
title. Change `\projecttitle` in `main.tex` after the team approves a final title.
No individual task allocation has been invented. Review the preface and the
technical interpretations as a team before submission.

## Build

With TeX Live or MiKTeX installed, run from this directory:

```powershell
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Alternatively use `tectonic main.tex`. The initial Tectonic build downloads
its LaTeX resources. The compiled, visually checked 20-page preview is available
at `../output/pdf/design_project_report.pdf`.

## Refresh results

From the project root:

```powershell
python latex/build_report_assets.py
```

This reads existing experiments and legacy baseline metrics; it does not train
models. The generated tables, figures and `generated/results_snapshot.json`
retain the current report snapshot and should accompany the LaTeX source.
They allow the report to be compiled without redistributing raw datasets or
large trained models. Refreshing them requires the local experiment artifacts.

The narrative contains the 29 October 2026 values. After refreshing tables for
new experiments, update the abstract, introduction, discussion and conclusion
as well. Tables use the latest completed run per detector/setting rather than
the historically highest test score. Results are exploratory: test outcomes
were inspected during development, model inputs differ, and the two Elliptic
settings overlap in their validation/test periods.
