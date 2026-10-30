"""Elliptic transaction classification with chronological, labeled-only evaluation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from legacy.train_ieee_cis import scores

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "datasets/eliptic"
FILES = ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")


def load_data(source):
    source = Path(source)
    features = pd.read_csv(source / FILES[0], header=None, dtype={0: "int64", 1: "int16"}, low_memory=False)
    if features.shape[1] != 167:
        raise ValueError("Elliptic features file must have 167 columns and no header.")
    features.columns = ["txId", "step", *[f"feature_{i}" for i in range(1, 166)]]
    if features.txId.duplicated().any() or features.step.isna().any():
        raise ValueError("Elliptic transaction IDs or steps are invalid.")
    classes = pd.read_csv(source / FILES[1], dtype={"txId": "int64", "class": "string"})
    if classes.txId.duplicated().any() or not classes['class'].isin(["1", "2", "unknown"]).all():
        raise ValueError("Elliptic class file contains invalid IDs or classes.")
    features = features.merge(classes, on="txId", how="left", validate="one_to_one", sort=False)
    if features['class'].isna().any() or len(classes) != len(features):
        raise ValueError("Every Elliptic transaction must have exactly one class entry.")
    edges = pd.read_csv(source / FILES[2], dtype="int64")
    index = pd.Index(features.txId)
    src, dst = index.get_indexer(edges["txId1"]), index.get_indexer(edges["txId2"])
    if (src < 0).any() or (dst < 0).any():
        raise ValueError("Elliptic graph references unknown transactions.")
    times = features.step.to_numpy()
    if not np.all(times[src] == times[dst]):
        raise ValueError("Graph snapshots require each edge to stay within a time step.")
    return features, np.stack([src, dst])


def train(out, params, model_kind, source=None, dataset="elliptic"):
    if dataset not in ("elliptic", "elliptic_pre"):
        raise ValueError("Unknown Elliptic evaluation split.")
    print("Loading Elliptic transaction features, labels and graph...", flush=True)
    frame, edges = load_data(source or DATA)
    times = frame.step.to_numpy()
    if dataset == "elliptic_pre":
        masks = {"train": (times >= 1) & (times <= 28), "validation": (times >= 29) & (times <= 34), "test": (times >= 35) & (times <= 42)}
        protocol = "train 1-28, validation 29-34, test 35-42; steps 43-49 excluded"
    else:
        masks = {"train": (times >= 1) & (times <= 34), "validation": (times >= 35) & (times <= 42), "test": (times >= 43) & (times <= 49)}
        protocol = "train 1-34, validation 35-42, test 43-49"
    if not all(mask.any() for mask in masks.values()) or not np.all((times >= 1) & (times <= 49)):
        raise ValueError("Expected Elliptic time steps 1–49 and data in all three splits.")
    known = frame['class'].isin(["1", "2"]).to_numpy()
    labels = (frame['class'] == "1").to_numpy(dtype=np.uint8)
    for name, mask in masks.items():
        if np.unique(labels[mask & known]).size != 2:
            raise ValueError(f"{name} split needs both labeled classes.")
    # The 94 local fields include the time step, which is used only for splitting.
    feature_names = [f"feature_{i}" for i in range(1, 94)]
    matrix = frame[feature_names].to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Elliptic local features contain invalid values.")
    graph_model = model_kind in ("elliptic_graphsage", "elliptic_gcn", "elliptic_gat")
    history = {}
    best = None
    train_mask, val_mask, test_mask = (masks[x] & known for x in ("train", "validation", "test"))
    weight = float((train_mask.sum() - labels[train_mask].sum()) / labels[train_mask].sum())
    if graph_model:
        from gnn.train_elliptic_gnn import train_gnn
        model, settings, history, best, val_scores, probabilities = train_gnn(matrix, labels, known, masks, edges, params, model_kind)
    else:
        if model_kind == "elliptic_graph_xgboost":
            incoming = np.bincount(edges[1], minlength=len(frame)).astype(np.float32)
            outgoing = np.bincount(edges[0], minlength=len(frame)).astype(np.float32)
            matrix = np.column_stack((matrix, incoming, outgoing))
            feature_names += ["snapshot_in_degree", "snapshot_out_degree"]
        if model_kind in ("elliptic_logistic", "elliptic_forest"):
            from sklearn.pipeline import make_pipeline
            if model_kind == "elliptic_logistic":
                from sklearn.linear_model import LogisticRegression
                settings = {"class_weight": "balanced", "max_iter": params["max_iter"], "random_state": 42}
                model = make_pipeline(StandardScaler(), LogisticRegression(**settings))
            else:
                from sklearn.ensemble import RandomForestClassifier
                settings = {"n_estimators": params["trees"], "max_depth": params["max_depth"], "min_samples_leaf": params["min_samples_leaf"], "class_weight": "balanced", "n_jobs": 8, "random_state": 42}
                model = RandomForestClassifier(**settings)
            model.fit(matrix[train_mask], labels[train_mask])
            val_scores = model.predict_proba(matrix[val_mask])[:, 1]
            probabilities = model.predict_proba(matrix[test_mask])[:, 1]
            values = np.abs(model[-1].coef_[0]) if model_kind == "elliptic_logistic" else model.feature_importances_
            importance = "absolute_standardized_coefficient" if model_kind == "elliptic_logistic" else "impurity"
        elif model_kind in ("elliptic_xgboost", "elliptic_graph_xgboost"):
            import xgboost as xgb
            settings = {"objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist", "device": params["device"], "max_depth": params["max_depth"], "eta": params["learning_rate"], "scale_pos_weight": weight, "seed": 42, "nthread": 8}
            dtrain = xgb.DMatrix(matrix[train_mask], label=labels[train_mask], feature_names=feature_names)
            dval = xgb.DMatrix(matrix[val_mask], label=labels[val_mask], feature_names=feature_names)
            model = xgb.train(settings, dtrain, params["rounds"], evals=[(dtrain, "train"), (dval, "validation")], early_stopping_rounds=params["early_stopping"], evals_result=history, verbose_eval=50)
            best = model.best_iteration + 1
            val_scores = model.predict(dval, iteration_range=(0, best))
            probabilities = model.predict(xgb.DMatrix(matrix[test_mask], feature_names=feature_names), iteration_range=(0, best))
            values = [model.get_score(importance_type="gain").get(name, 0) for name in feature_names]
            importance = "gain"
        elif model_kind == "elliptic_catboost":
            from catboost import CatBoostClassifier
            settings = {"iterations": params["rounds"], "depth": params["max_depth"], "learning_rate": params["learning_rate"], "loss_function": "Logloss", "eval_metric": "AUC", "class_weights": [1., weight], "random_seed": 42, "thread_count": 8, "allow_writing_files": False}
            model = CatBoostClassifier(**settings)
            model.fit(matrix[train_mask], labels[train_mask], eval_set=(matrix[val_mask], labels[val_mask]), early_stopping_rounds=params["early_stopping"], verbose=50)
            best = model.best_iteration_ + 1
            val_scores = model.predict_proba(matrix[val_mask])[:, 1]
            probabilities = model.predict_proba(matrix[test_mask])[:, 1]
            values, importance = model.get_feature_importance(), "catboost"
        elif model_kind == "elliptic_lightgbm":
            import lightgbm as lgb
            settings = {"objective": "binary", "metric": "None", "learning_rate": params["learning_rate"], "max_depth": params["max_depth"], "scale_pos_weight": weight, "seed": 42, "num_threads": 8, "verbosity": -1}
            dtrain = lgb.Dataset(matrix[train_mask], label=labels[train_mask], feature_name=feature_names)
            dval = lgb.Dataset(matrix[val_mask], label=labels[val_mask], reference=dtrain)
            def ap(predictions, dataset):
                return "average_precision", average_precision_score(dataset.get_label(), predictions), True
            results = {}
            model = lgb.train(settings, dtrain, params["rounds"], valid_sets=[dval], valid_names=["validation"], feval=ap, callbacks=[lgb.early_stopping(params["early_stopping"]), lgb.log_evaluation(50), lgb.record_evaluation(results)])
            best = model.best_iteration
            history = {"validation": {"aucpr": results["validation"]["average_precision"]}}
            val_scores = model.predict(matrix[val_mask], num_iteration=best)
            probabilities = model.predict(matrix[test_mask], num_iteration=best)
            values, importance = model.feature_importance(importance_type="gain"), "lightgbm_gain"
        else:
            raise ValueError(f"Unknown Elliptic model: {model_kind}")
    precision, recall, thresholds = precision_recall_curve(labels[val_mask], val_scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f1)])
    validation = scores(labels[val_mask], val_scores, threshold, "validation")
    validation["decision_threshold"] = threshold
    metrics = scores(labels[test_mask], probabilities, threshold, "test")
    metrics.update(frozen_validation_threshold=threshold, threshold_was_optimized_on_test=False, best_iteration_from_validation=best)
    out.mkdir(parents=True, exist_ok=True)
    if graph_model:
        import torch
        model["decision_threshold"] = threshold
        torch.save(model, out / "elliptic_model.pt")
        importance = "none"
    else:
        if model_kind in ("elliptic_xgboost", "elliptic_graph_xgboost"):
            model.save_model(out / "elliptic_model.json")
        elif model_kind == "elliptic_catboost":
            model.save_model(str(out / "elliptic_model.cbm"))
        elif model_kind == "elliptic_lightgbm":
            model.save_model(str(out / "elliptic_model.txt"))
        else:
            import joblib
            joblib.dump(model, out / "elliptic_model.joblib")
        pd.DataFrame({"feature": feature_names, "gain": values}).to_csv(out / "elliptic_feature_importance.csv", index=False)
    split_info = {name: {"nodes": int(mask.sum()), "labeled_rows": int((mask & known).sum()), "unknown_rows": int((mask & ~known).sum()), "illicit_rows": int(labels[mask & known].sum()), "first_step": int(times[mask].min()), "last_step": int(times[mask].max())} for name, mask in masks.items()}
    config = {"parameters": settings, "features": feature_names, "importance_kind": importance, "splits": split_info, "dataset": dataset,
              "protocol": f"labeled nodes only; {protocol}; 93 local features excluding step",
              "graph_protocol": "same-step graph snapshots, including unlabeled nodes; offline transductive evaluation" if graph_model or model_kind == "elliptic_graph_xgboost" else None}
    for name, value in (("elliptic_validation_metrics.json", validation), ("elliptic_test_metrics.json", metrics), ("elliptic_training_history.json", history), ("elliptic_config.json", config)):
        (out / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    test = frame.loc[test_mask]
    pd.DataFrame({"row": np.arange(len(test)), "transaction_id": test.txId.to_numpy(), "step": test.step.to_numpy(), "type": "Bilinmiyor", "amount": "", "label": labels[test_mask], "probability": np.asarray(probabilities, dtype=np.float64)}).to_csv(out / "test_predictions.csv", index=False)
    print(f"Elliptic completed: {len(test):,} labeled test nodes, F1={metrics['f1_score']:.4f}", flush=True)
    return out / "elliptic_test_metrics.json"
