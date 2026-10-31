"""Label-free mappings into fixed semantic fields. Never open class files."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ("paysim", "paysim_no_balance", "ieee_cis", "elliptic", "elliptic_pre")


def _read(path, allowed, required):
    columns = set(pd.read_csv(path, nrows=0).columns)
    if missing := set(required) - columns:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")
    return pd.read_csv(path, usecols=[c for c in allowed if c in columns], low_memory=False)


def load_features(dataset, root=ROOT, split="test"):
    if dataset not in DATASETS or split not in ("all", "validation", "test"):
        raise ValueError("Unsupported dataset or prediction period.")
    root = Path(root)
    metadata = {"dataset": dataset, "split": split, "labels_read": False}
    if dataset in ("paysim", "paysim_no_balance"):
        path = root / (f"output/data/paysim/splits/{split}.csv" if split != "all" else "datasets/paysim/fraud_data.csv")
        allowed = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "nameDest"]
        if dataset == 'paysim_no_balance':
            allowed = ['step','type','amount']
        frame = _read(path, allowed, ["step", "type", "amount"])
        features = pd.DataFrame({"amount": frame.amount,
                                 "is_debit": frame.type.isin(["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT"]).astype(int),
                                 "is_cash_movement": frame.type.isin(["TRANSFER", "CASH_OUT"]).astype(int)})
        for original, common in [("oldbalanceOrg", "sender_balance_before"), ("newbalanceOrig", "sender_balance_after"),
                                 ("oldbalanceDest", "receiver_balance_before"), ("newbalanceDest", "receiver_balance_after")]:
            if original in frame:
                features[common] = frame[original]
        if {"oldbalanceDest", "newbalanceDest"}.issubset(frame.columns):
            known = frame.type.isin(["TRANSFER", "CASH_OUT"]) & ((frame.oldbalanceDest > 0) | (frame.newbalanceDest > 0))
            if "nameDest" in frame:
                known &= ~frame.nameDest.astype("string").str.startswith("M").fillna(True)
            features["receiver_balance_known"] = known.astype(int)
        context = pd.DataFrame({"step": frame.step, "type": frame.type, "amount": frame.amount,
                                "source_row": np.arange(len(frame))})
        metadata.update(source=str(path.relative_to(root)), balance_included=dataset=='paysim',
                        protocol="offline; post-transaction balances may be used" if dataset=='paysim' else "balance fields excluded; V3 has no applicable high-confidence PAYSim rule without balances")
    elif dataset == "ieee_cis":
        path = root / "datasets/ieee_cis/train_transaction.csv"
        match_columns = [f"M{i}" for i in (1, 2, 3, 5, 6, 7, 8, 9)]
        frame = _read(path, ["TransactionID", "TransactionDT", "TransactionAmt", *[f"card{i}" for i in range(1, 7)], "addr1", "addr2",
                             *match_columns, "P_emaildomain", "R_emaildomain"],
                      ["TransactionID", "TransactionDT", "TransactionAmt", "card1"])
        if frame.TransactionID.isna().any() or frame.TransactionID.duplicated().any():
            raise ValueError("IEEE-CIS IDs must be present and unique.")
        identity_path = root / "datasets/ieee_cis/train_identity.csv"
        if identity_path.is_file():
            identity = _read(identity_path, ["TransactionID", "DeviceInfo"], ["TransactionID"])
            if identity.TransactionID.isna().any() or identity.TransactionID.duplicated().any():
                raise ValueError("IEEE-CIS identity IDs must be present and unique.")
            frame = frame.merge(identity, on="TransactionID", how="left", sort=False, validate="one_to_one")
        frame['TransactionDT'] = pd.to_numeric(frame.TransactionDT, errors="raise")
        times = frame.TransactionDT.to_numpy()
        if not np.isfinite(times).all() or (times < 0).any() or (times != np.floor(times)).any():
            raise ValueError("IEEE-CIS timestamps must be non-negative finite integers.")
        frame = frame.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
        keys = [c for c in [*[f"card{i}" for i in range(1, 7)], "addr1", "addr2", "P_emaildomain", "DeviceInfo"] if c in frame]
        key_values = frame[keys].astype("string").fillna("?")
        entity = key_values[keys[0]]
        for name in keys[1:]:
            entity = entity.str.cat(key_values[name], sep="|")
        entity = entity.where(frame.card1.notna())
        observed = pd.DataFrame({"entity": entity, "time": frame.TransactionDT, "amount": frame.TransactionAmt})
        # Same-timestamp transactions cannot observe one another.
        valid = observed.dropna(subset=["entity"])
        ticks = valid.drop_duplicates(["entity", "time"], keep="last").sort_values(["entity", "time"]).reset_index(drop=True)
        counts = valid.groupby(["entity", "time"]).size()
        ticks['events'] = counts.reindex(pd.MultiIndex.from_frame(ticks[['entity', 'time']])).to_numpy()
        ticks["previous_amount"] = ticks.groupby("entity", sort=False).amount.shift()
        ticks["seconds_since_previous"] = ticks.time - ticks.groupby("entity", sort=False).time.shift()
        # Ordered event lookups, not fitted distributions; current timestamp is excluded.
        entity_codes = ticks.groupby("entity", sort=False).ngroup().to_numpy()
        ordered = np.rec.fromarrays([entity_codes, ticks.time.to_numpy()], names="entity,time")
        prefix = np.r_[0, ticks.events.to_numpy().cumsum()]
        for name, seconds in (("events_last_hour", 3600), ("events_last_day", 86400)):
            lower = np.rec.fromarrays([entity_codes, ticks.time.to_numpy()-seconds], names="entity,time")
            ticks[name] = prefix[np.arange(len(ticks))] - prefix[np.searchsorted(ordered, lower)]
        history_fields = ["previous_amount", "seconds_since_previous", "events_last_hour", "events_last_day"]
        prior = observed[["entity", "time"]].merge(ticks[["entity", "time", *history_fields]],
                                                   on=["entity", "time"], how="left", sort=False, validate="many_to_one")
        features = prior[history_fields].copy()
        features["amount"] = frame.TransactionAmt
        present = [c for c in match_columns if c in frame]
        if present:
            known = frame[present].isin(["T", "F"]).sum(axis=1)
            features["match_flags_known"] = known.where(known > 0)
            features["match_flags_failed"] = frame[present].eq("F").sum(axis=1).where(known > 0)
        if {"P_emaildomain", "R_emaildomain"}.issubset(frame.columns):
            known = frame.P_emaildomain.notna() & frame.R_emaildomain.notna()
            features["email_mismatch"] = frame.P_emaildomain.ne(frame.R_emaildomain).astype(float).where(known)
        context = pd.DataFrame({"transaction_id": frame.TransactionID, "step": frame.TransactionDT,
                                "type": "unknown", "amount": frame.TransactionAmt})
        if split != "all":
            cutoff = frame.TransactionDT.iloc[int(len(frame) * .85)]
            start = frame.TransactionDT.iloc[int(len(frame) * .70)]
            keep = frame.TransactionDT >= cutoff if split=='test' else (frame.TransactionDT>=start)&(frame.TransactionDT<cutoff)
            features, context = features.loc[keep], context.loc[keep]
        metadata.update(source=str(path.relative_to(root)), entity_keys=keys,
                        protocol="strict-prior event lookups; address, email and optional device refine card proxies; T/F flags; no claim of verified customer identity")
    else:
        path = root / "datasets/eliptic/elliptic_txs_features.csv"
        frame = pd.read_csv(path, header=None, usecols=[0, 1], names=["transaction_id", "step"])
        if frame.transaction_id.isna().any() or frame.transaction_id.duplicated().any():
            raise ValueError("Elliptic IDs must be present and unique.")
        edges = pd.read_csv(root / "datasets/eliptic/elliptic_txs_edgelist.csv", usecols=["txId1", "txId2"]).drop_duplicates()
        index = pd.Index(frame.transaction_id)
        src, dst = index.get_indexer(edges.txId1), index.get_indexer(edges.txId2)
        if (src < 0).any() or (dst < 0).any() or not np.array_equal(frame.step.to_numpy()[src], frame.step.to_numpy()[dst]):
            raise ValueError("Graph edges must reference known IDs in the same snapshot.")
        features = pd.DataFrame({"incoming_links": frame.transaction_id.map(edges.txId2.value_counts()).fillna(0),
                                 "outgoing_links": frame.transaction_id.map(edges.txId1.value_counts()).fillna(0)})
        incoming = features.incoming_links.to_numpy()
        outgoing = features.outgoing_links.to_numpy()
        narrow = (incoming == 1) & (outgoing >= 1) & (outgoing <= 2)
        def neighbor_fraction(mask):
            supported = np.bincount(src, weights=mask[dst], minlength=len(frame)) + np.bincount(dst, weights=mask[src], minlength=len(frame))
            return np.divide(supported, incoming+outgoing, out=np.zeros(len(frame)), where=(incoming+outgoing)>0)
        features["chain_peer_fraction"] = neighbor_fraction(narrow)
        supported = narrow.copy()
        depth = np.zeros(len(frame), dtype=int)
        for _ in range(3):
            supported = narrow & (neighbor_fraction(supported) >= .5)
            depth += supported
        features["chain_depth"] = depth
        context = frame.assign(type="unknown", amount=np.nan)
        bounds = ((35,42) if dataset=='elliptic_pre' else (43,49)) if split=='test' else ((29,34) if dataset=='elliptic_pre' else (35,42)) if split=='validation' else (1,42 if dataset=='elliptic_pre' else 49)
        keep = frame.step.between(*bounds)
        features, context = features.loc[keep], context.loc[keep]
        metadata.update(source=str(path.relative_to(root)), protocol="offline same-step graph motifs with three fixed neighborhood rounds; no labels; anonymous numeric features ignored")
    times = pd.to_numeric(context.step, errors="raise")
    if not np.isfinite(times).all() or (times < 0).any() or (times != np.floor(times)).any():
        raise ValueError("Transaction times must be non-negative finite integer steps.")
    return features.reset_index(drop=True), context.reset_index(drop=True), metadata
