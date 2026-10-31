"""Map each dataset into numeric features, time, labels and optional context."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def add_type_features(features, values, train_mask):
    values = values.astype("string").fillna("__missing__")
    categories = sorted(values[train_mask].unique().tolist())
    encoded = pd.get_dummies(pd.Categorical(values, categories=categories), prefix="type", dtype=np.float32)
    encoded.index = features.index
    return pd.concat([features, encoded], axis=1)


def load(dataset, root=ROOT):
    root = Path(root)
    if dataset in ("paysim", "paysim_no_balance"):
        parts = []
        for name in ("train", "validation", "test"):
            columns = ['step','type','amount','isFraud'] + (['oldbalanceOrg'] if dataset=='paysim' else [])
            frame = pd.read_csv(root / "output/data/paysim/splits" / f"{name}.csv", usecols=columns, dtype={"step": "int32", "amount": "float32", "oldbalanceOrg": "float32", "isFraud": "uint8"})
            frame["_split"] = name
            parts.append(frame)
        frame = pd.concat(parts, ignore_index=True)
        mask = {name: frame._split.to_numpy() == name for name in ("train", "validation", "test")}
        if not (frame.loc[mask["train"], "step"].max() < frame.loc[mask["validation"], "step"].min() and frame.loc[mask["validation"], "step"].max() < frame.loc[mask["test"], "step"].min()):
            raise ValueError("PAYSim splits must be time ordered.")
        features = pd.DataFrame({"log_amount": np.log1p(frame.amount.clip(lower=0))})
        if dataset=='paysim':
            features['log_sender_balance_before'] = np.log1p(frame.oldbalanceOrg.clip(lower=0))
        features = add_type_features(features, frame.type, mask["train"])
        labels = frame.isFraud.to_numpy(dtype=np.uint8)
        context = pd.DataFrame({"step": frame.step, "type": frame.type.fillna("unknown"), "amount": frame.amount})
    elif dataset == "ieee_cis":
        path = root / "datasets/ieee_cis/train_transaction.csv"
        header = pd.read_csv(path, nrows=0).columns
        numeric = [x for x in ["TransactionAmt", "dist1", "dist2", *[f"C{i}" for i in range(1, 15)], *[f"D{i}" for i in range(1, 16)]] if x in header]
        frame = pd.read_csv(path, usecols=["TransactionID", "TransactionDT", "isFraud", *(["ProductCD"] if "ProductCD" in header else []), *numeric], low_memory=False)
        if frame.TransactionID.duplicated().any() or frame.TransactionDT.isna().any():
            raise ValueError("IEEE-CIS transaction IDs or timestamps invalid.")
        frame = frame.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
        times = frame.TransactionDT.to_numpy()
        a, b = times[int(len(times)*.70)], times[int(len(times)*.85)]
        mask = {"train": times < a, "validation": (times >= a) & (times < b), "test": times >= b}
        features = frame[numeric].apply(pd.to_numeric, errors="coerce").astype(np.float32)
        if "ProductCD" in frame:
            features = add_type_features(features, frame.ProductCD, mask["train"])
        labels = frame.isFraud.to_numpy(dtype=np.uint8)
        context = pd.DataFrame({"transaction_id": frame.TransactionID, "step": times, "type": frame.ProductCD.fillna("unknown") if "ProductCD" in frame else "unknown", "amount": frame.TransactionAmt})
    elif dataset in ("elliptic", "elliptic_pre"):
        from legacy.train_elliptic import load_data
        frame, _ = load_data(root / "datasets/eliptic")
        times = frame.step.to_numpy()
        known = frame['class'].isin(["1", "2"]).to_numpy()
        if dataset == "elliptic_pre":
            mask = {"train": (times >= 1) & (times <= 28) & known, "validation": (times >= 29) & (times <= 34) & known, "test": (times >= 35) & (times <= 42) & known}
        else:
            mask = {"train": (times >= 1) & (times <= 34) & known, "validation": (times >= 35) & (times <= 42) & known, "test": (times >= 43) & (times <= 49) & known}
        features = frame[[f"feature_{i}" for i in range(1, 94)]].astype(np.float32)
        labels = (frame['class'] == "1").to_numpy(dtype=np.uint8)
        context = pd.DataFrame({"step": times, "type": "Bilinmiyor", "amount": "", "transaction_id": frame.txId})
    else:
        raise ValueError("Unknown dataset.")
    if not np.isin(labels, [0, 1]).all() or any(np.unique(labels[mask[name]]).size != 2 for name in mask):
        raise ValueError("Each split must contain both valid labeled classes.")
    return features, labels, mask, context
