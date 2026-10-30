"""Time-ordered IEEE-CIS XGBoost baseline using the labelled Kaggle training data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "datasets/ieee_cis"
FEATURES = ["TransactionDT", "TransactionAmt", "ProductCD", *[f"card{i}" for i in range(1, 7)],
            "addr1", "addr2", "dist1", "dist2", "P_emaildomain", "R_emaildomain",
            *[f"C{i}" for i in range(1, 15)], *[f"D{i}" for i in range(1, 16)],
            *[f"M{i}" for i in range(1, 10)]]
CATEGORICAL = {"ProductCD", *[f"card{i}" for i in range(1, 7)], "addr1", "addr2",
               "P_emaildomain", "R_emaildomain", *[f"M{i}" for i in range(1, 10)]}


def scores(labels, probabilities, threshold, split):
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"split": split, f"{split}_rows": int(len(labels)), f"{split}_fraud_rows": int(labels.sum()),
            "precision": float(precision), "recall": float(recall),
            "f1_score": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
            "pr_auc_average_precision": float(average_precision_score(labels, probabilities)),
            "roc_auc": float(roc_auc_score(labels, probabilities)), "true_positives": int(tp),
            "true_negatives": int(tn), "false_positives": int(fp), "false_negatives": int(fn)}


def train(out, params, source=None, model_kind="ieee_xgboost"):
    source = Path(source) if source else DATA / "train_transaction.csv"
    if not source.is_file():
        raise FileNotFoundError(f"IEEE-CIS train_transaction.csv bulunamadı: {source}. Kaggle yarışma dosyasını bu konuma yerleştirin.")
    header = pd.read_csv(source, nrows=0).columns.tolist()
    required = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud"}
    if missing := required - set(header):
        raise ValueError(f"IEEE-CIS dosyasında gerekli sütunlar eksik: {sorted(missing)}")
    features = [column for column in FEATURES if column in header]
    print("Loading IEEE-CIS labelled transactions...", flush=True)
    frame = pd.read_csv(source, usecols=["TransactionID", "isFraud", *features], low_memory=False)
    if frame["TransactionID"].duplicated().any() or frame["TransactionDT"].isna().any() or not frame["isFraud"].isin([0, 1]).all():
        raise ValueError("IEEE-CIS kimlikleri, zaman alanı veya fraud etiketleri geçersiz.")
    frame = frame.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
    if model_kind in ("ieee_behavioral", "ieee_graph", "ieee_graphsage"):
        from features.ieee_cis_features import add_history_features
        extra = add_history_features(frame, source.parent, model_kind != "ieee_behavioral")
        features.extend(extra)
    times = frame["TransactionDT"].to_numpy()
    train_cut = times[int(len(times) * 0.70)]
    val_cut = times[int(len(times) * 0.85)]
    train_mask, validation_mask, test_mask = times < train_cut, (times >= train_cut) & (times < val_cut), times >= val_cut
    masks = {"train": train_mask, "validation": validation_mask, "test": test_mask}
    labels = frame["isFraud"].to_numpy(dtype=np.uint8)
    for name, mask in masks.items():
        if mask.sum() == 0 or np.unique(labels[mask]).size != 2:
            raise ValueError(f"{name} ayrımında normal ve fraud örnekleri bulunmalı.")
    assert times[train_mask].max() < times[validation_mask].min() and times[validation_mask].max() < times[test_mask].min()
    encoded = pd.DataFrame(index=frame.index)
    categories = {}
    for name in features:
        column = frame[name]
        if not pd.api.types.is_numeric_dtype(column):
            values = column.astype("string")
            categories[name] = sorted(values[train_mask].dropna().unique().tolist())
            encoded[name] = pd.Categorical(values.where(values.isin(categories[name])), categories=categories[name]).codes.astype(np.float32)
            encoded.loc[encoded[name] == -1, name] = np.nan
        else:
            encoded[name] = pd.to_numeric(column, errors="coerce").astype(np.float32)
    weight = float((train_mask.sum() - labels[train_mask].sum()) / labels[train_mask].sum())
    history = {}
    if model_kind in ("ieee_xgboost", "ieee_behavioral", "ieee_graph"):
        import xgboost as xgb
        settings = {"objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist",
                    "device": params["device"], "max_depth": params["max_depth"], "eta": params["learning_rate"],
                    "scale_pos_weight": weight, "seed": 42, "nthread": 8}
        dtrain = xgb.QuantileDMatrix(encoded.loc[train_mask], label=labels[train_mask])
        dval = xgb.QuantileDMatrix(encoded.loc[validation_mask], label=labels[validation_mask], ref=dtrain)
        model = xgb.train(settings, dtrain, num_boost_round=params["rounds"], evals=[(dtrain, "train"), (dval, "validation")],
                          early_stopping_rounds=params["early_stopping"], evals_result=history, verbose_eval=50)
        best = model.best_iteration + 1
        val_scores = model.predict(dval, iteration_range=(0, best))
        probabilities = model.predict(xgb.DMatrix(encoded.loc[test_mask]), iteration_range=(0, best))
    elif model_kind in ("ieee_catboost", "ieee_lightgbm"):
        native = encoded.copy()
        categorical = [name for name in features if name in CATEGORICAL]
        for name in categorical:
            values = frame[name].astype("string").fillna("__missing__")
            categories[name] = sorted(values[train_mask].unique().tolist())
            if model_kind == "ieee_catboost":
                native[name] = values.astype(str)
            else:
                native[name] = pd.Categorical(values.where(values.isin(categories[name])), categories=categories[name])
        if model_kind == "ieee_catboost":
            from catboost import CatBoostClassifier
            settings = {"iterations": params["rounds"], "depth": params["max_depth"], "learning_rate": params["learning_rate"],
                        "loss_function": "Logloss", "eval_metric": "AUC", "class_weights": [1.0, weight],
                        "random_seed": 42, "thread_count": 8, "allow_writing_files": False}
            model = CatBoostClassifier(**settings)
            model.fit(native.loc[train_mask], labels[train_mask], cat_features=categorical,
                      eval_set=(native.loc[validation_mask], labels[validation_mask]),
                      early_stopping_rounds=params["early_stopping"], verbose=50)
            best = model.best_iteration_ + 1
            val_scores = model.predict_proba(native.loc[validation_mask])[:, 1]
            probabilities = model.predict_proba(native.loc[test_mask])[:, 1]
        else:
            import lightgbm as lgb
            settings = {"objective": "binary", "metric": "None", "learning_rate": params["learning_rate"],
                        "max_depth": params["max_depth"], "scale_pos_weight": weight,
                        "seed": 42, "num_threads": 8, "verbosity": -1}
            dtrain = lgb.Dataset(native.loc[train_mask], label=labels[train_mask], categorical_feature=categorical)
            dval = lgb.Dataset(native.loc[validation_mask], label=labels[validation_mask], categorical_feature=categorical, reference=dtrain)
            def average_precision(predictions, dataset):
                return "average_precision", average_precision_score(dataset.get_label(), predictions), True
            results = {}
            model = lgb.train(settings, dtrain, num_boost_round=params["rounds"], valid_sets=[dval], valid_names=["validation"],
                              feval=average_precision, callbacks=[lgb.early_stopping(params["early_stopping"]), lgb.log_evaluation(50), lgb.record_evaluation(results)])
            history = {"validation": {"aucpr": results["validation"]["average_precision"]}}
            best = model.best_iteration
            val_scores = model.predict(native.loc[validation_mask], num_iteration=best)
            probabilities = model.predict(native.loc[test_mask], num_iteration=best)
    elif model_kind == "ieee_graphsage":
        from gnn.ieee_graphsage import train_graphsage
        model, settings, history, best, val_scores, probabilities = train_graphsage(frame, encoded, labels, masks, params)
    elif model_kind in ("ieee_logistic", "ieee_forest"):
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        if model_kind == "ieee_logistic":
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            settings = {"class_weight": "balanced", "max_iter": params["max_iter"], "random_state": 42}
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(**settings))
        else:
            from sklearn.ensemble import RandomForestClassifier
            settings = {"n_estimators": params["trees"], "max_depth": params["max_depth"],
                        "min_samples_leaf": params["min_samples_leaf"], "class_weight": "balanced", "n_jobs": 8, "random_state": 42}
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RandomForestClassifier(**settings))
        print(f"Training {model_kind} on {int(train_mask.sum()):,} transactions...", flush=True)
        model.fit(encoded.loc[train_mask], labels[train_mask])
        val_scores = model.predict_proba(encoded.loc[validation_mask])[:, 1]
        probabilities = model.predict_proba(encoded.loc[test_mask])[:, 1]
        best = None
    else:
        raise ValueError(f"Unsupported IEEE-CIS model: {model_kind}")
    precision, recall, thresholds = precision_recall_curve(labels[validation_mask], val_scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f1)])
    validation = scores(labels[validation_mask], val_scores, threshold, "validation")
    validation["decision_threshold"] = threshold
    metrics = scores(labels[test_mask], probabilities, threshold, "test")
    metrics.update(frozen_validation_threshold=threshold, threshold_was_optimized_on_test=False, best_iteration_from_validation=best)
    out.mkdir(parents=True, exist_ok=True)
    if model_kind in ("ieee_xgboost", "ieee_behavioral", "ieee_graph"):
        model.save_model(out / "ieee_xgboost_model.json")
    elif model_kind == "ieee_graphsage":
        import torch
        model["decision_threshold"] = threshold
        model["features"] = features
        model["categorical_train_values"] = categories
        torch.save(model, out / "ieee_graphsage_model.pt")
    elif model_kind in ("ieee_catboost", "ieee_lightgbm"):
        model.save_model(str(out / ("ieee_catboost_model.cbm" if model_kind == "ieee_catboost" else "ieee_lightgbm_model.txt")))
        values = model.get_feature_importance() if model_kind == "ieee_catboost" else model.feature_importance(importance_type="gain")
        pd.DataFrame({"feature": features, "gain": values}).sort_values("gain", ascending=False).to_csv(out / "ieee_feature_importance.csv", index=False)
    else:
        import joblib
        joblib.dump(model, out / f"{model_kind}_model.joblib")
        estimator = model.steps[-1][1]
        values = np.abs(estimator.coef_[0]) if model_kind == "ieee_logistic" else estimator.feature_importances_
        pd.DataFrame({"feature": features, "gain": values}).sort_values("gain", ascending=False).to_csv(out / "ieee_feature_importance.csv", index=False)
    (out / "ieee_validation_metrics.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    (out / "ieee_test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "ieee_training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    split_info = {name: {"rows": int(mask.sum()), "fraud_rows": int(labels[mask].sum()),
                         "first_time": int(times[mask].min()), "last_time": int(times[mask].max())} for name, mask in masks.items()}
    (out / "ieee_config.json").write_text(json.dumps({"parameters": settings, "features": features, "categorical_train_values": categories,
                                                      "model_kind": model_kind, "importance_kind": "none" if model_kind == "ieee_graphsage" else "absolute_standardized_coefficient" if model_kind == "ieee_logistic" else "impurity" if model_kind == "ieee_forest" else "catboost" if model_kind == "ieee_catboost" else "lightgbm_gain" if model_kind == "ieee_lightgbm" else "gain",
                                                      "splits": split_info, "source": source.name,
                                                      "graph_definition": "card1-6 and addr1 proxy linked to DeviceInfo, otherwise P_emaildomain; missing identifiers are unique per transaction" if model_kind in ("ieee_graph", "ieee_graphsage") else None,
                                                      "time_unit": "seconds from an unknown reference"}, indent=2), encoding="utf-8")
    test_frame = frame.loc[test_mask]
    pd.DataFrame({"row": np.arange(len(test_frame)), "step": test_frame["TransactionDT"].to_numpy(),
                  "type": test_frame["ProductCD"].fillna("unknown").astype(str).to_numpy() if "ProductCD" in test_frame else "unknown",
                  "amount": test_frame["TransactionAmt"].to_numpy(), "label": labels[test_mask], "probability": probabilities.astype(np.float64)}).to_csv(out / "test_predictions.csv", index=False)
    print(f"IEEE-CIS completed: {len(test_frame):,} holdout transactions, F1={metrics['f1_score']:.4f}", flush=True)
    return out / "ieee_test_metrics.json"
