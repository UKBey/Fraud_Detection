"""Refresh report tables and figures from recorded local experiment artifacts."""
import json
from pathlib import Path
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
GENERATED = BASE / "generated"
IMAGES = BASE / "images"
SETTINGS = {"paysim": "PAYSim", "ieee_cis": "IEEE-CIS", "elliptic_pre": "Elliptic before step 43", "elliptic": "Elliptic stress test"}
NAMES = {"full": "Full XGBoost", "no_balance": "No-balance XGBoost", "behavioral": "Behavioral XGBoost", "graph": "Behavioral + Graph", "graphsage": "GraphSAGE", "logistic": "Logistic regression", "forest": "Random Forest", "xgboost": "XGBoost", "catboost": "CatBoost", "lightgbm": "LightGBM", "graph_xgboost": "Graph + XGBoost", "gcn": "GCN", "gat": "GAT", "risk_rules": "Common risk v2", "lightgbm_extended": "Extended LightGBM"}
LEGACY = {"full": "output/legacy/baseline_models/xgboost_test_metrics.json", "no_balance": "output/legacy/no_balance_models/xgboost_no_balance_metrics.json", "behavioral": "output/legacy/behavioral_models/behavioral_metrics.json", "graph": "output/legacy/graph_baseline_models/graph_metrics.json", "graphsage": "output/legacy/graphsage_models/graphsage_test_metrics.json"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_name(key):
    for prefix in ("ieee_", "paysim_", "elliptic_"):
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    return NAMES.get(key, key)


def main():
    GENERATED.mkdir(exist_ok=True)
    records = []
    for path in sorted((ROOT / "output/runs").glob("*/run.json")):
        run = read(path)
        if run.get("status") == "completed" and run.get("dataset") in SETTINGS and run.get("metrics"):
            run["source"] = str(path.relative_to(ROOT)).replace("\\", "/")
            records.append(run)
    for model, source in LEGACY.items():
        path = ROOT / source
        if path.is_file():
            records.append({"id": "legacy-" + model, "model": model, "dataset": "paysim", "metrics": read(path), "finished_at": "", "source": source})
    latest = {}
    for run in sorted(records, key=lambda r: r.get("finished_at", ""), reverse=True):
        latest.setdefault((run["dataset"], run["model"]), run)
    if not all((dataset, "risk_rules") in latest for dataset in SETTINGS):
        raise RuntimeError("All four completed common-risk experiments are required.")
    for run in latest.values():
        metrics = run["metrics"]
        tp, fp, fn = (metrics[k] for k in ("true_positives", "false_positives", "false_negatives"))
        expected = (tp / (tp + fp) if tp + fp else 0,
                    tp / (tp + fn) if tp + fn else 0,
                    2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
        actual = tuple(metrics[k] for k in ("precision", "recall", "f1_score"))
        if not np.allclose(actual, expected, atol=1e-5):
            raise ValueError(f"Metrics disagree with error counts: {run['source']}")
    for dataset, name in SETTINGS.items():
        runs = sorted([r for (d, _), r in latest.items() if d == dataset], key=lambda r: r["metrics"]["f1_score"], reverse=True)
        prevalence = latest[(dataset, "risk_rules")]["metrics"]
        rate = 100 * prevalence["test_fraud_rows"] / prevalence["test_rows"]
        lines = [r"\begin{table}[htbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}", rf"\caption{{Recorded test results for {name}. P, R, F1 and AP are percentages; $\tau$ is selected by validation F1. No-skill AP reference (test prevalence): {rate:.2f}\%.}}", rf"\label{{tab:results-{dataset.replace('_','-')}}}", r"\begin{tabular}{lrrrrrrr}", r"\toprule", r"Method & $\tau$ & P & R & F1 & AP & FP & FN \\", r"\midrule"]
        for run in runs:
            m = run["metrics"]
            threshold = m.get("decision_threshold", m.get("frozen_validation_threshold"))
            if threshold is None or m.get("threshold_was_optimized_on_test") is not False:
                raise ValueError(f"Missing frozen validation-threshold provenance: {run['source']}")
            lines.append(model_name(run["model"]) + f" & {threshold:.6f} & " + " & ".join(f"{m[k]*100:.2f}" for k in ("precision", "recall", "f1_score", "pr_auc_average_precision")) + f" & {m['false_positives']:,} & {m['false_negatives']:,}" + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (GENERATED / f"results_{dataset}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    split_lines = [r"\begin{table}[htbp]\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\caption{Row counts ($n$) and positive counts ($+$) in every chronological partition. Elliptic counts include labeled nodes only.}", r"\label{tab:split-counts}", r"\begin{tabular}{lrrrrrr}\toprule", r"Setting & Train $n$ & Train $+$ & Val. $n$ & Val. $+$ & Test $n$ & Test $+$ \\\midrule"]
    for dataset, name in SETTINGS.items():
        run = latest[(dataset, "risk_rules")]
        conf = read(ROOT / run["source"]).get("id")
        config = read(ROOT / "output/runs" / conf / "artifacts/risk_config.json")
        sizes = [config["splits"][s][k] for s in ("train", "validation", "test") for k in ("rows", "fraud_rows")]
        split_lines.append(name + " & " + " & ".join(f"{v:,}" for v in sizes) + r" \\")
    split_lines += [r"\bottomrule\end{tabular}\end{table}"]
    (GENERATED / "split_counts.tex").write_text("\n".join(split_lines) + "\n", encoding="utf-8")
    snapshot = {"generated_utc": datetime.now(timezone.utc).isoformat(), "selection": "latest completed run per dataset/model; no best-test-run selection", "runs": list(latest.values())}
    (GENERATED / "results_snapshot.json").write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    labels = ["PAYSim", "IEEE-CIS", "Elliptic\npre-43", "Elliptic\nstress"]
    for ax, metric, title in zip(axes, ("f1_score", "pr_auc_average_precision"), ("F1", "Average precision")):
        x = np.arange(4)
        risk = [latest[(d, "risk_rules")]["metrics"][metric]*100 for d in SETTINGS]
        best = [max(r["metrics"][metric] for (setting, model), r in latest.items() if setting == d and model != "risk_rules")*100 for d in SETTINGS]
        ax.bar(x-.18, risk, .36, label="Common risk v2", color="#2166ac")
        ax.bar(x+.18, best, .36, label="Highest recorded baseline", color="#8ca56b")
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.set_ylabel("Percent")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=10, loc="upper right")
    fig.savefig(IMAGES / "recorded_results.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set(xlim=(0, 10), ylim=(0, 4.4)); ax.axis("off")
    boxes = [(0.2,2.6,"Data sources\nPAYSim / IEEE-CIS / Elliptic"), (3.6,2.6,"Dataset adapters\nFeatures, labels, time partitions"), (7.0,2.6,"Detector\nCommon algorithm / baselines"), (0.2,.5,"Dashboard\nSelect, launch, inspect, cancel"), (3.6,.5,"Isolated worker processes\nFit on train; select on validation"), (7.0,.5,"Experiment artifacts\nScores, metrics, model, logs")]
    for x,y,label in boxes:
        ax.add_patch(FancyBboxPatch((x,y),2.8,1.1,boxstyle="round,pad=0.08",facecolor="#edf3f8",edgecolor="#23435c",linewidth=1.2))
        ax.text(x+1.4,y+.55,label,ha="center",va="center",fontsize=11)
    for start,end in [((3.0,3.15),(3.5,3.15)),((6.4,3.15),(6.9,3.15)),((3.0,1.05),(3.5,1.05)),((6.4,1.05),(6.9,1.05)),((8.4,2.5),(8.4,1.7)),((5.0,2.5),(5.0,1.7))]:
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=12,color="#23435c"))
    fig.tight_layout()
    fig.savefig(IMAGES / "system_architecture.png", dpi=180)
    plt.close(fig)
    print(f"Generated tables, figures and provenance snapshot in {GENERATED}")


if __name__ == "__main__":
    main()
