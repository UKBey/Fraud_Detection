# Fixed-rule fraud model (v3)

Select **Sabit Kurallı Risk Algoritması** in the dashboard. This is
separate from the supervised common-reference algorithm. Existing v1/v2 results
remain in their original experiment directories; new runs record policy v3.

`fixed_rule_model.py` is the only policy code. It has no fitting method,
label input, learned distribution, class frequency or threshold optimization.
The threshold remains **0.60** for every dataset. All limits and weights are
manually defined. Scores are risk points, not fraud probabilities.

## What changed

V1 falsely treated overspending as strong fraud evidence and added several
correlated warnings for the same event. It also supplied only two behavioral
inputs to IEEE-CIS and only degrees to Elliptic, leaving little usable signal.
V2 corrected these design weaknesses without learning replacement weights.
V3 removes the first-observed-age rule: first appearance in this file is not
account creation. Address, email and optional device fields refine IEEE-CIS
history matching. A narrow graph chain alone no longer triggers a fraud alert.

**Observed limitation:** the development rerun improved PAYSim markedly, but
IEEE-CIS and both Elliptic settings remained poor in v2 and produced more false
alarms. Those results are retained as failed experiments. V3 graph-only inputs
receive `limited_graph_evidence`: their score cannot reach the fixed threshold.
This prevents unsupported alerts, but **does not solve Elliptic fraud detection**.
The version comparisons are in `output/fixed_rules/v3_comparison.json`.

Measured development results (same periods and row counts in each version):

| Setting | V1 F1 | V2 F1 | V3 F1 | V3 TP / FP / FN |
|---|---:|---:|---:|---:|
| PAYSim | 0.032% | 97.88% | 97.88% | 1,200 / 0 / 52 |
| IEEE-CIS | 0% | 0.61% | 0.83% | 14 / 290 / 3,069 |
| Elliptic pre-disruption | 0% | 0.19% | 0% | 0 / 0 / 914 |
| Elliptic stress | 0% | 0% | 0% | 0 / 0 / 169 |

IEEE-CIS V3 reduces V2's 529 false alarms to 290 but remains ineffective;
average precision also declines from 3.18% to 3.12%. Elliptic produces no alerts,
so its zero false alarms are not evidence of successful detection. All known
illicit transactions in those two settings are missed.

Rules return severity in [0, 1]. Each contribution is severity times the
maximum points below. **Only the highest contribution within each evidence
group counts.** Group maxima are summed, divided by 100 and capped at 1.
Missing inputs disable the affected rule without renormalizing other weights.

| Group | Rule | Maximum points | Fixed condition / severity |
|---|---|---:|---|
| Balance | Full balance exit | 85 | Cash transfer/cash-out, positive amount matches prior sender balance within max(0.01, one ppm), final balance <= 0.01 |
| Balance | Overspend | 10 | Debit exceeds positive prior balance by over 1%; weak by itself |
| Balance | Sender mismatch | 20 | Debit balance-change error > 1% of max(amount, prior balance) |
| Balance | Receiver mismatch | 15 | Observable receiver credit balance-change error > 1% |
| Amount | Amount jump | 30 | Linear severity from 3x to 10x the strictly preceding positive amount |
| Velocity | Rapid repeat | 15 | Linear severity from 1 at zero seconds to 0 at 60 seconds |
| Velocity | Hourly burst | 45 | Linear severity from 3 to 12 strictly prior events in one hour |
| Velocity | Daily burst | 35 | Linear severity from 10 to 50 strictly prior events in 24 hours |
| Identity | Multiple match failures | 55 | At least three known T/F flags; failed fraction multiplied by linear severity from one to four failures |
| Identity | Email mismatch | 5 | Different known purchaser/recipient domains; weak by itself |
| Graph | Hub | 10 | Maximum distinct degree grows in severity from 10 to 50; weak by itself |
| Graph | Narrow chain | 35 | Review evidence only: one incoming and one/two outgoing links; narrow-neighbor fraction times three-round neighborhood support |

The full-balance rule is a screening heuristic, not proof that every complete
withdrawal is fraudulent. High-degree graph nodes can be legitimate services.
The original [Elliptic study](https://arxiv.org/abs/1908.02591) discusses this
distinction and the role of low-input transactions in avoiding clustering;
it does not validate our chain rule or numeric weights.

## Adapter boundaries

`fixed_rule_adapters.py` reads explicit input-column whitelists, never the
fraud column or Elliptic class file. It does not reuse trained preprocessing.

- **PAYSim:** Cash-movement semantics, amount and available before/after
  balances. Merchant receiver balances and all-zero receiver placeholders are
  not considered observed credits. Post-transaction fields make this offline
  screening, not verified pre-authorization detection.
- **IEEE-CIS:** Card1-6, available address fields, purchaser email domain and
  optional DeviceInfo define history proxies. Previous amount/time and event
  counts use fixed one-hour/day windows. Current-timestamp
  records are excluded together, including from event counts. T/F flags from
  M1–M3 and M5–M9 are counted as match indicators; M4's opaque category is not
  assigned an invented meaning. Email-domain mismatch is weak evidence.
  Proxies can merge different customers or split the same customer's history;
  they are not verified customer identities. Only TransactionID and DeviceInfo
  are read from the optional identity file. No account-age rule is applied.
- **Elliptic:** Unique directed links and label-free chain motifs. Three fixed
  support passes examine the same-step snapshot; this is offline. Anonymous
  numeric fields are still ignored rather than treated as arbitrary risk
  indicators. Local topology alone has limited ability to identify illicit
  behavior; legitimate chains can look identical.

These event counts and graph passes are input extraction with fixed windows,
not fitted thresholds or a statistical reference. A new dataset needs a
semantic adapter into the same accepted fields. Missing evidence is reported
as `insufficient_evidence` when no rule can be checked, with no alert. Graph-only
rows receive `limited_graph_evidence`, also without an alert. Both remain in
evaluation as non-alerts, including every missed illicit transaction; neither
status means a transaction is known to be legitimate.

## Prediction and optional evaluation

```powershell
python -m dashboard.ml.rules.run_fixed_rules --dataset paysim --output output/fixed_rules/v3/paysim
python -m dashboard.ml.rules.run_fixed_rules --dataset paysim_no_balance --output output/fixed_rules/v3/paysim_no_balance
python -m dashboard.ml.rules.run_fixed_rules --dataset ieee_cis --output output/fixed_rules/v3/ieee_cis
python -m dashboard.ml.rules.run_fixed_rules --dataset elliptic_pre --output output/fixed_rules/v3/elliptic_pre
python -m dashboard.ml.rules.run_fixed_rules --dataset elliptic --output output/fixed_rules/v3/elliptic
```

Prediction requires NumPy and pandas. Each output contains `predictions.csv`,
the identical `fixed_rule_model.json` policy and a dataset-specific
`fixed_config.json`. Predictions include rule reasons, group contributions,
policy version and evidence coverage. `--split all` scores all available
rows; the default uses the existing chronological test period.

Add `--evaluate` to read labels **after prediction has been exported** and
compute metrics using scikit-learn. Unknown Elliptic classes are excluded only
from evaluation. Dashboard launches use this evaluation mode. No label value
can change the runtime policy or predictions. The old bulk common-reference
button still runs the separate supervised algorithm; select this model explicitly.

## Evaluation honesty

Previous test outcomes informed the manual v2/v3 redesigns. These periods are therefore
development comparisons, not independent final holdouts. The policy snapshot
records `design_used_previous_test_feedback: true`, and current metrics record
`independent_final_test: false`. No automatic parameter search or label-based
fitting is performed. A fresh chronological dataset is needed for a final
generalization claim. Identical fixed policy files across all four settings
were checked when producing `output/fixed_rules/v3_comparison.json` for the four
original settings. The dashboard additionally exposes the balance-free PAYSim
adapter. It supplies no balance-derived inputs; V3 has no remaining strong
PAYSim rule in that setting, so it produces no fraud alerts. The policy itself
is unchanged by the dashboard reorganization.
