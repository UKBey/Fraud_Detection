# Common reference risk algorithm

The same scoring code is applied to all datasets through `risk_adapters.py`.
Version 2 builds bins from normal training examples and compares smoothed
normal/fraud frequencies in each bin using labeled training data only. Each
feature contributes signed evidence weighted by its training-set class
separation; the combined evidence is mapped to a bounded relative risk score.
Missing values have their own bin. Version 1 used only deviation from normal;
previously recorded runs retain their original metrics and thresholds.

This score is relative anomaly evidence, not a calibrated fraud probability.
Anomalous transactions can be legitimate and fraud can look normal. New dashboard
jobs select the threshold by validation F1. The results slider explores other
thresholds on saved test predictions without changing the recorded decision.
Scores greater than or equal to
the threshold are flagged. Test labels do not influence the reference or
threshold. `risk_model.json` records the fitted reference and
decision threshold. Per-dataset features, split boundaries and metrics are
recorded alongside it.

PAYSim uses transaction type, log-transformed amount and sender balance before
the transaction; IEEE-CIS uses product type and available transaction amount, distance, C and D
fields; Elliptic uses 93 local numeric features and evaluates only labeled nodes.
The algorithm does not use categorical or graph relations. Feature availability
differs, so comparisons with models using more inputs measure the combined effect
of the method and its inputs. IEEE-CIS and Elliptic use the same time boundaries
as their respective dashboard models; PAYSim uses the existing split files.
