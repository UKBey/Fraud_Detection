"""IEEE-CIS LightGBM with transaction, identity and strict-history features."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from features.ieee_cis_features import add_history_features
from legacy.train_ieee_cis import CATEGORICAL, DATA, FEATURES, scores


def train(out, params, source=None):
    source = Path(source) if source else DATA
    transaction = source / "train_transaction.csv"
    identity_file = source / "train_identity.csv"
    if not transaction.is_file() or not identity_file.is_file():
        raise FileNotFoundError("IEEE-CIS extended model requires train_transaction.csv and train_identity.csv.")
    header = pd.read_csv(transaction, nrows=0).columns.tolist()
    if not {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud", "card1"}.issubset(header):
        raise ValueError("IEEE-CIS transaction data is missing required columns.")
    transaction_features = [x for x in FEATURES if x in header] + [x for x in header if x.startswith("V") and x[1:].isdigit()]
    print("Loading IEEE-CIS transactions and identity...", flush=True)
    frame = pd.read_csv(transaction, usecols=["TransactionID", "isFraud", *transaction_features],
                        dtype={x: "float32" for x in transaction_features if x.startswith("V") and x[1:].isdigit()}, low_memory=False)
    if frame.TransactionID.duplicated().any() or frame.TransactionDT.isna().any() or not frame.isFraud.isin([0, 1]).all():
        raise ValueError("Invalid transaction IDs, timestamps or fraud labels.")
    frame = frame.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
    identity = pd.read_csv(identity_file, low_memory=False)
    if "TransactionID" not in identity or identity.TransactionID.duplicated().any():
        raise ValueError("Identity TransactionID must exist and be unique.")
    identity = identity.set_index("TransactionID")
    identity = identity[[col for col in identity.columns if col.startswith("id_") or col in ("DeviceType", "DeviceInfo")]]
    identity_columns = identity.columns.tolist()
    frame = frame.join(identity, on="TransactionID", validate="one_to_one")
    del identity
    times = frame.TransactionDT.to_numpy()
    cut_train, cut_val = times[int(len(times) * .70)], times[int(len(times) * .85)]
    masks = {"train": times < cut_train, "validation": (times >= cut_train) & (times < cut_val), "test": times >= cut_val}
    labels = frame.isFraud.to_numpy(dtype=np.uint8)
    for name, mask in masks.items():
        if not mask.any() or np.unique(labels[mask]).size != 2:
            raise ValueError(f"{name} split must contain both fraud and normal rows.")
    print("Building strictly prior transaction history...", flush=True)
    history_frame = frame[["TransactionID", "TransactionDT", "TransactionAmt", *[x for x in ["card1", "card2", "card3", "card4", "card5", "card6", "addr1"] if x in frame]]].copy()
    history_features = add_history_features(history_frame, source, False)
    amount = frame.TransactionAmt.to_numpy(dtype=np.float64)
    derived = {name: history_frame[name] for name in history_features}
    derived.update(amount_log1p=np.log1p(np.maximum(amount, 0)).astype(np.float32),
                   amount_fraction=(amount - np.floor(amount)).astype(np.float32),
                   relative_hour=((times // 3600) % 24).astype(np.float32),
                   identity_missing_count=frame[identity_columns].isna().sum(axis=1).astype(np.float32))
    features = transaction_features + identity_columns + history_features + ["amount_log1p", "amount_fraction", "relative_hour", "identity_missing_count"]
    categorical, category_values, columns = [], {}, {}
    for name in features:
        col = pd.Series(derived[name], index=frame.index) if name in derived else frame[name]
        if name in CATEGORICAL or not pd.api.types.is_numeric_dtype(col):
            values = col.astype("string")
            categories = sorted(values[masks["train"]].dropna().unique().tolist())
            columns[name] = pd.Categorical(values.where(values.isin(categories)), categories=categories)
            categorical.append(name)
            category_values[name] = categories
        else:
            columns[name] = pd.to_numeric(col, errors="coerce").astype(np.float32)
    native = pd.DataFrame(columns, index=frame.index)
    weight = float((masks["train"].sum() - labels[masks["train"]].sum()) / labels[masks["train"]].sum())
    settings = {"objective": "binary", "metric": "None", "learning_rate": params["learning_rate"],
                "max_depth": params["max_depth"], "scale_pos_weight": weight, "seed": 42, "num_threads": 8, "verbosity": -1}
    dtrain = lgb.Dataset(native.loc[masks["train"]], label=labels[masks["train"]], categorical_feature=categorical)
    dval = lgb.Dataset(native.loc[masks["validation"]], label=labels[masks["validation"]], categorical_feature=categorical, reference=dtrain)
    def ap(predictions, dataset):
        return "average_precision", average_precision_score(dataset.get_label(), predictions), True
    results = {}
    print(f"Training on {len(features)} features; validation average precision selects the best iteration...", flush=True)
    model = lgb.train(settings, dtrain, num_boost_round=params["rounds"], valid_sets=[dval], valid_names=["validation"], feval=ap,
                      callbacks=[lgb.early_stopping(params["early_stopping"]), lgb.log_evaluation(50), lgb.record_evaluation(results)])
    best = model.best_iteration
    val_scores = model.predict(native.loc[masks["validation"]], num_iteration=best)
    precision, recall, thresholds = precision_recall_curve(labels[masks["validation"]], val_scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f1)])
    probabilities = model.predict(native.loc[masks["test"]], num_iteration=best)
    validation = scores(labels[masks["validation"]], val_scores, threshold, "validation")
    validation["decision_threshold"] = threshold
    metrics = scores(labels[masks["test"]], probabilities, threshold, "test")
    metrics.update(frozen_validation_threshold=threshold, threshold_was_optimized_on_test=False, best_iteration_from_validation=best)
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / "ieee_lightgbm_extended.txt"))
    pd.DataFrame({"feature": features, "gain": model.feature_importance(importance_type="gain")}).to_csv(out / "ieee_feature_importance.csv", index=False)
    split_info = {name: {"rows": int(mask.sum()), "fraud_rows": int(labels[mask].sum()),
                         "first_time": int(times[mask].min()), "last_time": int(times[mask].max())} for name, mask in masks.items()}
    config = {"parameters": settings, "features": features, "categorical_train_values": category_values,
              "importance_kind": "lightgbm_gain", "splits": split_info, "source": transaction.name,
              "identity_source": identity_file.name, "history": "strictly earlier timestamp; no labels", "time_unit": "seconds from unknown reference"}
    for name, value in (("ieee_validation_metrics.json", validation), ("ieee_test_metrics.json", metrics),
                        ("ieee_training_history.json", {"validation": {"aucpr": results["validation"]["average_precision"]}}), ("ieee_config.json", config)):
        (out / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    test = frame.loc[masks["test"]]
    pd.DataFrame({"row": np.arange(len(test)), "step": test.TransactionDT.to_numpy(),
                  "type": test.ProductCD.fillna("unknown").astype(str).to_numpy() if "ProductCD" in test else "unknown",
                  "amount": test.TransactionAmt.to_numpy(), "label": labels[masks["test"]], "probability": probabilities}).to_csv(out / "test_predictions.csv", index=False)
    print(f"IEEE-CIS extended completed: F1={metrics['f1_score']:.4f}", flush=True)
    return out / "ieee_test_metrics.json"
