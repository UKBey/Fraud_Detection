"""Additional PAYSim baselines trained on the existing temporal splits."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from legacy.train_ieee_cis import scores

ROOT = Path(__file__).resolve().parents[3]
NUMERIC = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]


def train(out, params, model_kind, source=None):
    source = Path(source) if source else ROOT / "output/data/paysim/splits"
    frames, labels = {}, {}
    for split in ("train", "validation", "test"):
        print(f"Loading PAYSim {split} split...", flush=True)
        frame = pd.read_csv(source / f"{split}.csv", usecols=["type", *NUMERIC, "isFraud"],
                            dtype={**{name: "float32" for name in NUMERIC}, "type": "category", "isFraud": "uint8"})
        labels[split] = frame.pop("isFraud").to_numpy()
        if not np.isin(labels[split], [0, 1]).all() or np.unique(labels[split]).size != 2:
            raise ValueError(f"{split} split must contain both valid classes.")
        frames[split] = frame
    if not (frames["train"].step.max() < frames["validation"].step.min() and frames["validation"].step.max() < frames["test"].step.min()):
        raise ValueError("PAYSim time splits must be strictly ordered.")
    categories = sorted(frames["train"]["type"].dropna().astype(str).unique().tolist())
    for frame in frames.values():
        values = frame["type"].astype("string").fillna("__missing__")
        if model_kind == "paysim_catboost":
            frame["type"] = values.astype(str)
        elif model_kind == "paysim_lightgbm":
            frame["type"] = pd.Categorical(values.where(values.isin(categories)), categories=categories)
        else:
            frame["type"] = pd.Categorical(values.where(values.isin(categories)), categories=categories)
    if model_kind in ("paysim_logistic", "paysim_forest"):
        for split, frame in frames.items():
            frames[split] = pd.concat([frame[NUMERIC], pd.get_dummies(frame["type"], prefix="type", dtype=np.uint8)], axis=1)
    weight = float((len(labels["train"]) - labels["train"].sum()) / labels["train"].sum())
    history, best = {}, None
    if model_kind in ("paysim_logistic", "paysim_forest"):
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        if model_kind == "paysim_logistic":
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            settings = {"class_weight": "balanced", "max_iter": params["max_iter"], "random_state": 42}
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(**settings))
        else:
            from sklearn.ensemble import RandomForestClassifier
            settings = {"n_estimators": params["trees"], "max_depth": params["max_depth"], "min_samples_leaf": params["min_samples_leaf"],
                        "class_weight": "balanced", "n_jobs": 8, "random_state": 42}
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RandomForestClassifier(**settings))
        print(f"Training {model_kind} on {len(labels['train']):,} transactions...", flush=True)
        model.fit(frames["train"], labels["train"])
        val_scores = model.predict_proba(frames["validation"])[:, 1]
        probabilities = model.predict_proba(frames["test"])[:, 1]
        values = np.abs(model.steps[-1][1].coef_[0]) if model_kind == "paysim_logistic" else model.steps[-1][1].feature_importances_
        importance = "absolute_standardized_coefficient" if model_kind == "paysim_logistic" else "impurity"
    elif model_kind == "paysim_catboost":
        from catboost import CatBoostClassifier
        settings = {"iterations": params["rounds"], "depth": params["max_depth"], "learning_rate": params["learning_rate"],
                    "loss_function": "Logloss", "eval_metric": "AUC", "class_weights": [1.0, weight],
                    "random_seed": 42, "thread_count": 8, "allow_writing_files": False}
        model = CatBoostClassifier(**settings)
        model.fit(frames["train"], labels["train"], cat_features=["type"], eval_set=(frames["validation"], labels["validation"]),
                  early_stopping_rounds=params["early_stopping"], verbose=50)
        best = model.best_iteration_ + 1
        val_scores = model.predict_proba(frames["validation"])[:, 1]
        probabilities = model.predict_proba(frames["test"])[:, 1]
        values, importance = model.get_feature_importance(), "catboost"
    elif model_kind == "paysim_lightgbm":
        import lightgbm as lgb
        settings = {"objective": "binary", "metric": "None", "learning_rate": params["learning_rate"], "max_depth": params["max_depth"],
                    "scale_pos_weight": weight, "seed": 42, "num_threads": 8, "verbosity": -1}
        dtrain = lgb.Dataset(frames["train"], label=labels["train"], categorical_feature=["type"])
        dval = lgb.Dataset(frames["validation"], label=labels["validation"], categorical_feature=["type"], reference=dtrain)
        def ap(predictions, dataset):
            return "average_precision", average_precision_score(dataset.get_label(), predictions), True
        results = {}
        model = lgb.train(settings, dtrain, num_boost_round=params["rounds"], valid_sets=[dval], valid_names=["validation"], feval=ap,
                          callbacks=[lgb.early_stopping(params["early_stopping"]), lgb.log_evaluation(50), lgb.record_evaluation(results)])
        history = {"validation": {"aucpr": results["validation"]["average_precision"]}}
        best = model.best_iteration
        val_scores = model.predict(frames["validation"], num_iteration=best)
        probabilities = model.predict(frames["test"], num_iteration=best)
        values, importance = model.feature_importance(importance_type="gain"), "lightgbm_gain"
    else:
        raise ValueError(f"Unsupported PAYSim model: {model_kind}")
    precision, recall, thresholds = precision_recall_curve(labels["validation"], val_scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f1)])
    validation = scores(labels["validation"], val_scores, threshold, "validation")
    validation["decision_threshold"] = threshold
    metrics = scores(labels["test"], probabilities, threshold, "test")
    metrics.update(frozen_validation_threshold=threshold, threshold_was_optimized_on_test=False, best_iteration_from_validation=best)
    out.mkdir(parents=True, exist_ok=True)
    if model_kind == "paysim_catboost":
        model.save_model(str(out / "paysim_catboost_model.cbm"))
    elif model_kind == "paysim_lightgbm":
        model.save_model(str(out / "paysim_lightgbm_model.txt"))
    else:
        import joblib
        joblib.dump(model, out / f"{model_kind}_model.joblib")
    pd.DataFrame({"feature": frames["train"].columns, "gain": values}).to_csv(out / "paysim_feature_importance.csv", index=False)
    for name, obj in (("paysim_test_metrics.json", metrics), ("paysim_validation_metrics.json", validation),
                      ("paysim_training_history.json", history), ("paysim_config.json", {"parameters": settings, "features": list(frames["train"].columns),
                                                                                       "type_categories_train": categories, "importance_kind": importance})):
        (out / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")
    np.savez_compressed(out / "test_probabilities.npz", labels=labels["test"], probabilities=probabilities)
    print(f"PAYSim completed: F1={metrics['f1_score']:.4f}", flush=True)
    return out / "paysim_test_metrics.json"
