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

Use Tectonic or XeLaTeX for native Unicode fonts and searchable Turkish names.
With TeX Live or MiKTeX installed, run from this directory:

```powershell
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

Alternatively use `tectonic main.tex`. The initial Tectonic build downloads
its LaTeX resources. A pdfLaTeX/T1 fallback remains in the source for compatibility;
the delivered preview was compiled with Tectonic and checked for correct Unicode
extraction. The compiled, visually checked preview is available
at `../output/pdf/design_project_report.pdf`.

## Cover, Introduction and Background submission

Compile `initial_report.tex` to produce the limited submission. It reuses the
same cover and section sources, includes the contents, figure and table lists,
and omits the preface, abstract and later chapters. It retains the bibliography
supporting the background citations. Front matter uses Roman page numbers;
Introduction restarts Arabic numbering at 1. The figure and table lists state
that this preliminary submission contains no figures or tables.
The introduction in this edition contains research questions and a roadmap for
these two sections rather than results or references to omitted chapters.

```powershell
tectonic initial_report.tex
```

With XeLaTeX, use `xelatex initial_report.tex`, `bibtex initial_report`, then
run `xelatex initial_report.tex` twice. The verified export is placed at
`../output/pdf/design_project_intro_background.pdf`.

## Refresh results

From the project root:

```powershell
python latex/build_report_assets.py
python latex/audit_report_results.py
```

This reads existing experiments and legacy baseline metrics; it does not train
models. The audit helper recomputes the suspicious PAYSim metrics and a paired
time-step cluster bootstrap from saved Elliptic predictions. It also uses the
already generated feature-control result. The generated tables, figures and `generated/results_snapshot.json`
retain the current report snapshot and should accompany the LaTeX source.
They allow the report to be compiled without redistributing raw datasets or
large trained models. Refreshing them requires the local experiment artifacts.

The narrative contains the 29 October 2026 values. After refreshing tables for
new experiments, update the abstract, introduction, discussion and conclusion
as well. Tables use the latest completed run per detector/setting rather than
the historically highest test score. Results are exploratory: test outcomes
were inspected during development, model inputs differ, and the two Elliptic
settings overlap in their validation/test periods.

## Review and additional experiment

`REVIEW_RESOLUTION.md` classifies every supplied finding and records which
claims were confirmed, rejected or treated as optional recommendations.
`generated/review_diagnostics.json` retains the metric checks and uncertainty
settings. `generated/controlled_paysim.json` retains the additional report-only
XGBoost result using exactly the common adapter's seven PAYSim columns.

To rerun that additional training experiment explicitly:

```powershell
python latex/run_feature_control.py
python latex/audit_report_results.py
```

This does train a model, overwrites only the report's controlled-result JSON,
and leaves existing dashboard experiments and model artifacts intact. The
report includes its predefined 300-round budget and single-run limitations.
Performance metrics in prose and tables are percentages; decision thresholds
remain on their natural 0--1 scale.
