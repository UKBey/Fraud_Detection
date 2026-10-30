"""Past-only card and relationship features for IEEE-CIS transactions."""
import numpy as np
import pandas as pd


def add_history_features(frame, directory, with_graph):
    keys = [name for name in [*[f"card{i}" for i in range(1, 7)], "addr1"] if name in frame]
    if "card1" not in keys:
        raise ValueError("IEEE-CIS behavioral models require card1.")
    card = frame[keys].astype("string").fillna("?").agg("|".join, axis=1)
    card = card.where(frame["card1"].notna(), "missing:" + frame["TransactionID"].astype(str))
    frame["_card"] = card
    if with_graph:
        identity = directory / "train_identity.csv"
        if identity.is_file():
            device = pd.read_csv(identity, usecols=["TransactionID", "DeviceInfo"], low_memory=False)
            if device["TransactionID"].duplicated().any():
                raise ValueError("IEEE-CIS identity TransactionID values must be unique.")
            devices = frame[["TransactionID"]].merge(device, on="TransactionID", how="left", validate="one_to_one")["DeviceInfo"].astype("string")
        else:
            devices = pd.Series(pd.NA, index=frame.index, dtype="string")
        email = frame["P_emaildomain"].astype("string") if "P_emaildomain" in frame else pd.Series(pd.NA, index=frame.index, dtype="string")
        frame["_peer"] = ("device:" + devices).fillna("email:" + email).fillna("missing:" + frame["TransactionID"].astype(str))

    def previous_count(groups, name):
        columns = [*groups, "TransactionDT"]
        counts = frame.groupby(columns, sort=True, dropna=False).size().rename("count").reset_index()
        counts[name] = counts.groupby(groups, sort=False)["count"].cumsum() - counts["count"]
        frame[name] = frame[columns].merge(counts[columns + [name]], on=columns, how="left", sort=False, validate="many_to_one")[name].to_numpy(dtype=np.float32)

    previous_count(["_card"], "card_previous_count")
    columns = ["_card", "TransactionDT"]
    sums = frame.groupby(columns, sort=True)["TransactionAmt"].sum().reset_index()
    sums["card_previous_amount"] = sums.groupby("_card", sort=False)["TransactionAmt"].cumsum() - sums["TransactionAmt"]
    frame["card_previous_amount"] = frame[columns].merge(sums[columns + ["card_previous_amount"]], on=columns, how="left", sort=False, validate="many_to_one")["card_previous_amount"].to_numpy(dtype=np.float32)
    features = ["card_previous_count", "card_previous_amount"]
    if with_graph:
        previous_count(["_peer"], "peer_previous_count")
        previous_count(["_card", "_peer"], "pair_previous_count")
        features += ["peer_previous_count", "pair_previous_count"]
    return features
