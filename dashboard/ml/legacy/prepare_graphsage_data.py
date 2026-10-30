"""Prepare compact, strict-prior temporal artifacts for GraphSAGE transaction labels.

This script intentionally does not create a static feature vector from each account's
full lifetime. GraphSAGE instead receives a constant node feature and learns structure
through a time-filtered neighbor sampler. This avoids making future node aggregates
available to an earlier transaction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sqlite3

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_FILE = PROJECT_ROOT / "datasets/paysim/fraud_data.csv"
SPLIT_SUMMARY_FILE = PROJECT_ROOT / "output/data/paysim/splits" / "split_summary.csv"
BEHAVIORAL_METADATA_FILE = PROJECT_ROOT / "output/data/paysim/behavioral" / "behavioral_feature_metadata.json"
DATA_DIRECTORY = PROJECT_ROOT / "output/data/paysim/graphsage"
MAPPING_FILE = DATA_DIRECTORY / "node_mapping.sqlite"
CHUNK_SIZE = 250_000
READ_COLUMNS = ["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]


def load_split_ranges():
    ranges = pd.read_csv(SPLIT_SUMMARY_FILE).set_index("split")
    return {
        split: (int(row.first_step), int(row.last_step))
        for split, row in ranges.iterrows()
    }


def classify_steps(steps, split_ranges):
    labels = np.empty(len(steps), dtype=object)
    for split, (first_step, last_step) in split_ranges.items():
        mask = (steps >= first_step) & (steps <= last_step)
        labels[mask] = split
    if np.any(labels == None):  # noqa: E711 - intentional elementwise None check
        raise ValueError("A transaction step falls outside the temporal split ranges.")
    return labels


def initialize_mapping_database(connection):
    connection.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        CREATE TABLE nodes (
            node_id INTEGER PRIMARY KEY,
            account TEXT NOT NULL UNIQUE
        );
        """
    )


def map_accounts(connection, accounts):
    """Map account strings to compact zero-based IDs without retaining a Python map."""
    unique_accounts = list(dict.fromkeys(accounts))
    lookup = {}
    for start in range(0, len(unique_accounts), 900):
        subset = unique_accounts[start : start + 900]
        marks = ",".join("?" for _ in subset)
        query = f"SELECT account, node_id FROM nodes WHERE account IN ({marks})"
        lookup.update(connection.execute(query, subset).fetchall())
    if len(lookup) != len(unique_accounts):
        raise ValueError("An account was missing from the persistent node mapping.")
    return np.fromiter((lookup[account] - 1 for account in accounts), dtype=np.int32, count=len(accounts))


def create_memmap(path, shape, dtype):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing graphsage_data directory.",
    )
    args = parser.parse_args()
    required = [DATA_FILE, SPLIT_SUMMARY_FILE, BEHAVIORAL_METADATA_FILE]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required input is missing: {missing}")
    if DATA_DIRECTORY.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{DATA_DIRECTORY} already exists. Re-run with --overwrite only when "
                "you intentionally want to replace prepared artifacts."
            )
        shutil.rmtree(DATA_DIRECTORY)
    DATA_DIRECTORY.mkdir(parents=True)

    behavioral_metadata = json.loads(BEHAVIORAL_METADATA_FILE.read_text(encoding="utf-8"))
    type_categories = behavioral_metadata["type_categories_fit_on_train"]
    type_to_index = {category: index for index, category in enumerate(type_categories)}
    split_ranges = load_split_ranges()
    counts = {split: 0 for split in split_ranges}
    fraud_counts = {split: 0 for split in split_ranges}
    train_amount_sum = train_amount_squared_sum = 0.0
    previous_step = -1

    connection = sqlite3.connect(MAPPING_FILE)
    initialize_mapping_database(connection)
    print("Pass 1/2: creating persistent account mapping and allocation sizes...")
    for chunk in pd.read_csv(DATA_FILE, usecols=READ_COLUMNS, chunksize=CHUNK_SIZE):
        if int(chunk["step"].iat[0]) < previous_step or not chunk["step"].is_monotonic_increasing:
            raise ValueError("fraud_data.csv must remain sorted by ascending step.")
        previous_step = int(chunk["step"].iat[-1])
        connection.executemany(
            "INSERT OR IGNORE INTO nodes (account) VALUES (?)",
            ((account,) for account in chunk["nameOrig"]),
        )
        connection.executemany(
            "INSERT OR IGNORE INTO nodes (account) VALUES (?)",
            ((account,) for account in chunk["nameDest"]),
        )
        split_labels = classify_steps(chunk["step"].to_numpy(), split_ranges)
        for split in split_ranges:
            mask = split_labels == split
            counts[split] += int(mask.sum())
            fraud_counts[split] += int(chunk.loc[mask, "isFraud"].sum())
            if split == "train" and mask.any():
                values = chunk.loc[mask, "amount"].to_numpy(dtype=np.float64, copy=False)
                log_amounts = np.log1p(values)
                train_amount_sum += float(log_amounts.sum())
                train_amount_squared_sum += float(np.square(log_amounts).sum())
        connection.commit()

    node_count = int(connection.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
    if counts["train"] == 0 or fraud_counts["train"] == 0:
        raise ValueError("The train split must contain normal and fraud transactions.")
    amount_mean = train_amount_sum / counts["train"]
    amount_variance = max(train_amount_squared_sum / counts["train"] - amount_mean**2, 1e-12)
    amount_std = amount_variance**0.5
    train_first_step, train_last_step = split_ranges["train"]
    transaction_feature_dim = 1 + len(type_categories) + 1  # standardized log amount, type, train-scaled step

    print("Allocating memory-mapped graph and transaction arrays...")
    total_rows = sum(counts.values())
    # PyG message-passing and sampling kernels expect long-form node indices.
    edge_dtype = np.int64
    edge_index = create_memmap(DATA_DIRECTORY / "message_edge_index.npy", (2, 2 * total_rows), edge_dtype)
    edge_time = create_memmap(DATA_DIRECTORY / "message_edge_time.npy", (2 * total_rows,), np.float32)
    split_arrays = {}
    for split, rows in counts.items():
        split_arrays[split] = {
            "edge_label_index": create_memmap(DATA_DIRECTORY / f"{split}_edge_label_index.npy", (2, rows), edge_dtype),
            "edge_label": create_memmap(DATA_DIRECTORY / f"{split}_edge_label.npy", (rows,), np.uint8),
            "edge_label_time": create_memmap(DATA_DIRECTORY / f"{split}_edge_label_time.npy", (rows,), np.float32),
            "edge_attr": create_memmap(DATA_DIRECTORY / f"{split}_edge_attr.npy", (rows, transaction_feature_dim), np.float32),
        }
    offsets = {split: 0 for split in counts}
    edge_offset = 0
    previous_step = -1

    print("Pass 2/2: writing time-stamped graph edges and transaction labels...")
    for chunk in pd.read_csv(DATA_FILE, usecols=READ_COLUMNS, chunksize=CHUNK_SIZE):
        if int(chunk["step"].iat[0]) < previous_step or not chunk["step"].is_monotonic_increasing:
            raise ValueError("fraud_data.csv must remain sorted by ascending step.")
        previous_step = int(chunk["step"].iat[-1])
        senders = map_accounts(connection, chunk["nameOrig"].tolist())
        receivers = map_accounts(connection, chunk["nameDest"].tolist())
        steps = chunk["step"].to_numpy(dtype=np.float32, copy=False)
        row_count = len(chunk)
        edge_index[0, edge_offset : edge_offset + 2 * row_count : 2] = senders
        edge_index[1, edge_offset : edge_offset + 2 * row_count : 2] = receivers
        edge_index[0, edge_offset + 1 : edge_offset + 2 * row_count : 2] = receivers
        edge_index[1, edge_offset + 1 : edge_offset + 2 * row_count : 2] = senders
        edge_time[edge_offset : edge_offset + 2 * row_count : 2] = steps
        edge_time[edge_offset + 1 : edge_offset + 2 * row_count : 2] = steps
        edge_offset += 2 * row_count

        attributes = np.zeros((row_count, transaction_feature_dim), dtype=np.float32)
        attributes[:, 0] = (np.log1p(chunk["amount"].to_numpy(dtype=np.float32, copy=False)) - amount_mean) / amount_std
        type_indices = np.fromiter(
            (type_to_index[value] for value in chunk["type"]), dtype=np.intp, count=row_count
        )
        attributes[np.arange(row_count), 1 + type_indices] = 1.0
        attributes[:, -1] = (steps - train_first_step) / max(train_last_step - train_first_step, 1)
        split_labels = classify_steps(steps, split_ranges)
        fraud_labels = chunk["isFraud"].to_numpy(dtype=np.uint8, copy=False)
        for split in split_ranges:
            mask = split_labels == split
            size = int(mask.sum())
            if not size:
                continue
            start = offsets[split]
            stop = start + size
            arrays = split_arrays[split]
            arrays["edge_label_index"][:, start:stop] = np.stack((senders[mask], receivers[mask]))
            arrays["edge_label"] [start:stop] = fraud_labels[mask]
            # Strictly earlier than step t: this excludes the current edge and all same-step edges.
            arrays["edge_label_time"][start:stop] = steps[mask] - 0.5
            arrays["edge_attr"][start:stop] = attributes[mask]
            offsets[split] = stop

    connection.close()
    if edge_offset != 2 * total_rows or offsets != counts:
        raise ValueError("Prepared GraphSAGE artifact sizes do not match the source split counts.")
    for arrays in split_arrays.values():
        for array in arrays.values():
            array.flush()
    edge_index.flush()
    edge_time.flush()

    metadata = {
        "source_dataset": "PAYSim",
        "node_count": node_count,
        "message_edge_count": int(2 * total_rows),
        "original_directed_transaction_count": int(total_rows),
        "node_feature_definition": "A single constant 1.0. Dynamic temporal structure is learned through strict-prior sampled message edges; no future aggregate node feature is used.",
        "node_feature_dim": 1,
        "transaction_feature_definition": ["train-standardized log1p(amount)", *[f"type_{name}" for name in type_categories], "step_scaled_using_train_range"],
        "transaction_feature_dim": transaction_feature_dim,
        "type_categories_fit_on_train": type_categories,
        "train_amount_log1p_mean": amount_mean,
        "train_amount_log1p_std": amount_std,
        "train_step_range": [train_first_step, train_last_step],
        "splits": {
            split: {
                "rows": counts[split],
                "fraud_rows": fraud_counts[split],
                "edge_label_index_file": f"{split}_edge_label_index.npy",
                "edge_label_file": f"{split}_edge_label.npy",
                "edge_label_time_file": f"{split}_edge_label_time.npy",
                "edge_attr_file": f"{split}_edge_attr.npy",
            }
            for split in counts
        },
        "message_graph": {
            "edge_index_file": "message_edge_index.npy",
            "edge_time_file": "message_edge_time.npy",
            "message_passing_direction": "Each directed transaction is represented in both directions for neighborhood aggregation; the classifier retains sender/receiver order in its labelled transaction edge.",
        },
        "node_mapping": {
            "file": MAPPING_FILE.name,
            "format": "SQLite nodes(node_id, account)",
            "used_for": "Account-to-node-ID lookup only; account strings are not model inputs.",
        },
        "excluded_from_model": ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFlaggedFraud", "nameOrig", "nameDest"],
        "temporal_rule": "For a labelled transaction at step t, edge_label_time=t-0.5 and message edge_time=step. LinkNeighborLoader temporal sampling therefore exposes only step < t edges. Same-step edges and the labelled edge are excluded.",
        "target_rule": "isFraud is written only as a supervised transaction label and is never used in node, edge, or graph-state features.",
    }
    (DATA_DIRECTORY / "graphsage_data_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"GraphSAGE data preparation complete: {DATA_DIRECTORY}")
    print(f"Nodes: {node_count:,}; original transactions: {total_rows:,}")


if __name__ == "__main__":
    main()
