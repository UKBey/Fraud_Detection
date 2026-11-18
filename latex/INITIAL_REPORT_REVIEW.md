# Introduction and Background revision review

Reviewed on 31 October 2026. Language: English. Scope: cover, contents,
figure/table lists, Introduction, Background and cited references.

## Additional review follow-up

- The additional review describes an earlier 16-reference revision; this
  submission contains 23 references. Its suggested visible URLs, including the
  competition repository, were already present in the current bibliography.
- Matched the team name to the repository: `[ods.ai] No Fosters for Fraudsters`.
- Checked the fixed-policy model and Elliptic adapter: only graph fields are
  supplied, graph rules share a maximum aggregation group, and 35 points is
  below the fixed 60-point alert threshold.
- Checked the ensemble implementation: hard votes use saved base thresholds,
  whereas soft voting and stacking tune on the middle chronological block. The
  reference-risk trainer permits a manual threshold, and fixed rules use a
  predefined threshold; the report now distinguishes those cases from an
  automatically selected full-validation threshold. The 60-positive ranking
  count is identified as an observed snapshot, not a guarantee for future runs.

## Resolution of the latest external review

### Confirmed findings and corrections

- Repeated evaluation warnings obscured the narrative. They are now collected
  in Introduction Section 1.5. Removed revision-process prose and the unsolicited
  negative statement about an LLM explanation component.
- Background mixed concepts with project methodology. Detailed adapters,
  the 13-method catalog, scoring rules, data-access table, validation counts,
  search counts and temporal selection diagram are preserved in
  `sections/methodology_details.tex`, outside the initial submission.
- Expanded related work into PAYSim, IEEE-CIS and Elliptic subsections, with
  two research publications per source and a six-study comparison table.
  The competition implementation is explicitly separate from peer-reviewed work.
- Added foundational sigmoid-calibration, combination and stacking sources:
  Platt, Kittler, Wolpert, and Ting and Witten. Platt's 1999 manuscript and
  the 2000 published chapter are distinguished in the bibliography.
- Made URL/DOI addresses visible in print and protected ROC capitalization.
- Explained why the fixed Elliptic policy remains a common portability control,
  despite producing no alerts at its existing threshold, and its effect on
  two-member hard voting. No catalog entry or decision policy was changed.
- Recorded the search-selection risk from 60 positive ranking examples and
  up to 24,534 candidates in the same limitations section.

### Rejected or conditional findings

- **Old reference [16] cannot be verified: rejected.** The author's public
  repository names the team and explicitly describes stacking 20 LightGBM
  and five CatBoost models with LightGBM. The reference is now [22] because
  citation order changed. Source:
  <https://github.com/KovalevEvgeny/kaggle-fraud-detection>.
- **The Elliptic work is not a tutorial: rejected.** Both the authors' abstract
  and arXiv Comments call it a workshop tutorial. Retained that description:
  <https://arxiv.org/abs/1908.02591>.
- **Old Table 2 overlaps: not reproduced.** The previous PDF's model catalog
  was visually inspected at page 10; columns did not overlap. Text extraction
  joining adjacent cells was not evidence of visual overflow. The long method
  name nevertheless has an explicit line break in the reserved Method source.
  The current Table 2 is the literature comparison and also has no overlap.
- **Preface and abstract are missing: conditional, not an error in this scope.**
  They exist in the full template. The user requested only the cover,
  Introduction, Background and navigation lists for this submission.
- **Remove the fixed Elliptic policy: not applied.** This is a modeling choice,
  not a report correction. The user requested a common catalog and documentation
  changes only; the review's alternative of explaining its retention was used.

## Technical and academic content checks

- Retained the five-setting/three-source distinction and the shared 13-method
  catalog. Detailed split definitions and validation block counts were moved,
  not replaced by claims that the runtime protocol had changed.
- Retained the distinction between learned Common Reference Risk scoring and
  the separate predefined Fixed-Rule policy. Elliptic's 35-point ceiling versus
  the 60-point threshold remains explicit in Section 1.5.
- Preserved full-validation base-selection access, unequal threshold-selection
  policies, previously inspected holdouts and overlapping Elliptic periods
  as limitations. No independent validation repair is claimed.
- Checked source sizes and Elliptic label mapping, 93 local plus 72 aggregate
  features, class counts and both illicit proportions. Unknown labels are
  excluded from metric denominators; PAYSim isFlaggedFraud is excluded from inputs.
- Distinguished AP from trapezoidal PR-curve area and from threshold-dependent
  F1. The report identifies PR-AUC as the existing dashboard alias for AP.
- Checked dataset literature against primary papers and publisher/author records.
  Published performance values were not transferred to this project's settings.
- Confirmed student IDs, Turkish names, supervisor, SWE401 and Fall 2026--2027
  against the team's instructions. The project title remains a working title.

## Final PDF verification

- Compiled the final limited report with cached Tectonic: 15 A4 pages,
  one vector figure, two tables and 23 bibliography entries.
- Rendered every final page; checked the complete layout and inspected the
  tables, limitations, diagram and bibliography at full-page scale.
- Verified cover-name Unicode extraction, contents/list destinations,
  equation/citation resolution and external PDF links. Every cited bibliography
  entry has a visible URL or DOI.
- Found no unresolved references, overfull boxes, missing glyphs or text outside
  page bounds. Underfull-line warnings remain without visible clipping.
- Final checks and page renders:
  `output/tmp/pdfs/additional-review/`.
- Export: `output/pdf/design_project_intro_background.pdf`.
- Prior report sources/PDF were preserved in
  `output/backups/report_before_editorial_revision_20261031T184913Z.zip`.

All 83 application-source files in the pre-edit checksum manifest were compared
afterward and remained unchanged. No training, threshold, split or result change
was made. Decisions are recorded in root `notes.md` (K09). The older full-report
PDF and its historical results snapshot were not regenerated.
