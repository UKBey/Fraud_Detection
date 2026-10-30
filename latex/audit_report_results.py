"""Recompute suspicious metrics and conditional paired time-step uncertainty."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, f1_score

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent


def main():
    runs = json.loads((BASE / "generated/results_snapshot.json").read_text(encoding="utf-8"))["runs"]
    latest = {(r["dataset"], r["model"]): r for r in runs}
    diagnostics = {}
    for name in ("paysim_lightgbm", "paysim_forest"):
        run = latest[("paysim", name)]
        path = ROOT / "dashboard_runs" / run["id"] / "artifacts/test_predictions.csv"
        frame = pd.read_csv(path)
        score = frame.probability.to_numpy()
        threshold = run["metrics"]["frozen_validation_threshold"]
        ap = float(average_precision_score(frame.label, score))
        precision = float(precision_score(frame.label, score >= threshold))
        assert np.isclose(ap, run["metrics"]["pr_auc_average_precision"])
        assert np.isclose(precision, run["metrics"]["precision"])
        diagnostics[name] = {"source": str(path.relative_to(ROOT)), "unique_scores": len(np.unique(score)),
                             "score_min": float(score.min()), "score_max": float(score.max()),
                             "scores_equal_one": int((score == 1).sum()), "recomputed_ap": ap,
                             "recomputed_precision": precision, "threshold": threshold,
                             "best_iteration": run["metrics"].get("best_iteration_from_validation")}
    paired = []
    for model in ("risk_rules", "elliptic_forest"):
        run = latest[("elliptic_pre", model)]
        frame = pd.read_csv(ROOT / "dashboard_runs" / run["id"] / "artifacts/test_predictions.csv")
        if paired:
            assert np.array_equal(paired[0]["transaction_id"], frame.transaction_id)
            assert np.array_equal(paired[0]["label"], frame.label)
        frame["predicted"] = frame.probability >= run["metrics"]["frozen_validation_threshold"]
        paired.append(frame)
    steps = np.sort(paired[0].step.unique())
    assert steps.tolist() == list(range(35, 43))
    counts = []
    for frame in paired:
        counts.append(np.array([[int(((g.label == 1) & g.predicted).sum()),
                                 int(((g.label == 0) & g.predicted).sum()),
                                 int(((g.label == 1) & ~g.predicted).sum())]
                                for _, g in frame.groupby("step", sort=True)]))
    rng = np.random.default_rng(20261029)
    draws = rng.integers(len(steps), size=(5000, len(steps)))
    bootstrap = []
    for model_counts in counts:
        tp, fp, fn = model_counts[draws].sum(axis=1).T
        bootstrap.append(np.divide(2 * tp, 2 * tp + fp + fn,
                                  out=np.zeros(len(draws)), where=(2 * tp + fp + fn) > 0))
        sample = pd.concat([paired[len(bootstrap)-1].loc[lambda f: f.step == steps[k]] for k in draws[0]])
        assert np.isclose(bootstrap[-1][0], f1_score(sample.label, sample.predicted))
    interval = lambda v: np.quantile(v, [.025, .975]).tolist()
    uncertainty = {"method": "paired non-overlapping time-step cluster percentile bootstrap",
                   "replicates": len(draws), "seed": 20261029, "steps": steps.tolist(),
                   "risk_f1_95": interval(bootstrap[0]), "forest_f1_95": interval(bootstrap[1]),
                   "risk_minus_forest_f1_95": interval(bootstrap[0] - bootstrap[1]),
                   "run_ids": [latest[("elliptic_pre", m)]["id"] for m in ("risk_rules", "elliptic_forest")],
                   "limitations": "Eight exchangeable time-step clusters; conditional on fitted models and thresholds. Does not measure training-seed variation, dependence between steps, or selection bias."}
    (BASE / "generated/review_diagnostics.json").write_text(json.dumps({"diagnostics": diagnostics, "uncertainty": uncertainty}, indent=2), encoding="utf-8")
    control = json.loads((BASE / "generated/controlled_paysim.json").read_text(encoding="utf-8"))
    risk = latest[("paysim", "risk_rules")]["metrics"]
    m = control["metrics"]
    pct = lambda v: f"{100*v:.2f}"
    ci = lambda v: f"[{pct(v[0])}, {pct(v[1])}]"
    lines = [r"\paragraph{Feature-matched PAYSim experiment.}",
             "An additional report-only XGBoost run used exactly the common adapter's seven columns: log amount, log prior sender balance and five type indicators. It used all the same chronological rows, train-only positive-class weighting, seed 42, depth 6, learning rate 0.05, at most 300 boosting rounds and 50-round validation early stopping. Validation selected all 300 rounds and the F1 threshold; test outcomes were not used to retune this configuration.",
             r"\begin{table}[htbp]\centering\small",
             r"\caption{PAYSim feature-matched comparison. Metrics are percentages. This additional XGBoost run is separate from the dashboard snapshot.}\label{tab:feature-control}",
             r"\begin{tabular}{lrrrrr}\toprule Method & $\tau$ & F1 & AP & FP & FN \\\midrule",
             f"Common risk v2 & {risk['decision_threshold']:.6f} & {pct(risk['f1_score'])} & {pct(risk['pr_auc_average_precision'])} & {risk['false_positives']} & {risk['false_negatives']}" + r" \\",
             f"XGBoost, matched inputs & {control['threshold']:.6f} & {pct(m['f1_score'])} & {pct(m['pr_auc_average_precision'])} & {m['false_positives']} & {m['false_negatives']}" + r" \\",
             r"\bottomrule\end{tabular}\end{table}",
             "The higher XGBoost F1 and AP show that the PAYSim gap is not explained solely by balance availability. This is a feature control, not a repeated-seed study or equal-compute comparison; the models use different training procedures and may benefit differently from their budgets.",
             r"\paragraph{Conditional uncertainty on pre-change Elliptic.}",
             "Saved common-v2 and Random Forest predictions were paired by transaction ID and checked for identical labels. A paired time-step cluster bootstrap resampled the eight test steps (35--42) with replacement 5,000 times, using seed 20261029, and recomputed pooled F1. The 95\\% percentile intervals were " + ci(uncertainty['risk_f1_95']) + r"\% for common v2 and " + ci(uncertainty['forest_f1_95']) + r"\% for Random Forest. The interval for the paired F1 difference was " + ci(uncertainty['risk_minus_forest_f1_95']) + " percentage points.",
             "These intervals are conditional on the fitted models and frozen thresholds. Eight time-step clusters are assumed exchangeable; cross-step dependence may remain. Training-seed variability and test-driven selection are not covered, so the intervals do not establish general superiority."]
    (BASE / "generated/review_experiments.tex").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"diagnostics": diagnostics, "uncertainty": uncertainty}, indent=2))


if __name__ == "__main__":
    main()
