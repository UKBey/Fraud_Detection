"""Build local temporal graph features without exposing account identifiers."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_FILE = PROJECT_ROOT / "datasets/paysim/fraud_data.csv"
SPLITS_DIRECTORY = PROJECT_ROOT / "output/data/paysim/splits"
SPLIT_SUMMARY_FILE = SPLITS_DIRECTORY / "split_summary.csv"
FEATURE_DIRECTORY = PROJECT_ROOT / "output/data/paysim/graph"
CACHE_FILE = FEATURE_DIRECTORY / "graph_history_cache.sqlite"
CHUNK_SIZE = 250_000

# Account identifiers are used only to update local historical graph state.
READ_COLUMNS = ["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]
BASE_FEATURES = ["step", "type", "amount"]
GRAPH_FEATURES = [
    "sender_in_degree",
    "sender_out_degree",
    "sender_weighted_in_degree",
    "sender_weighted_out_degree",
    "receiver_in_degree",
    "receiver_out_degree",
    "receiver_weighted_in_degree",
    "receiver_weighted_out_degree",
    "sender_receiver_previous_edge_count",
    "sender_receiver_previous_total_amount",
    "sender_receiver_previous_mean_amount",
    "sender_receiver_previous_max_amount",
    "sender_receiver_previous_last_interaction_steps_ago",
    "has_previous_sender_receiver_relationship",
    "receiver_sender_previous_edge_count",
    "has_previous_reverse_relationship",
    "sender_previous_unique_neighbors",
    "receiver_previous_unique_neighbors",
    "sender_in_out_degree_ratio",
    "receiver_in_out_degree_ratio",
    "sender_weighted_in_out_ratio",
    "receiver_weighted_in_out_ratio",
    "sender_fan_out_last_6_steps",
    "sender_fan_out_last_24_steps",
    "sender_fan_in_last_6_steps",
    "sender_fan_in_last_24_steps",
    "receiver_fan_out_last_6_steps",
    "receiver_fan_out_last_24_steps",
    "receiver_fan_in_last_6_steps",
    "receiver_fan_in_last_24_steps",
]
TARGET = "isFraud"


def create_history_database(connection: sqlite3.Connection) -> None:
    """Create compact disk-backed graph state for the entire transaction history."""
    connection.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;
        PRAGMA cache_size = -200000;

        CREATE TABLE nodes (
            account TEXT PRIMARY KEY,
            in_degree INTEGER NOT NULL DEFAULT 0,
            out_degree INTEGER NOT NULL DEFAULT 0,
            weighted_in_degree REAL NOT NULL DEFAULT 0,
            weighted_out_degree REAL NOT NULL DEFAULT 0,
            unique_neighbors INTEGER NOT NULL DEFAULT 0
        ) WITHOUT ROWID;

        CREATE TABLE directed_pairs (
            sender TEXT NOT NULL,
            receiver TEXT NOT NULL,
            edge_count INTEGER NOT NULL DEFAULT 0,
            total_amount REAL NOT NULL DEFAULT 0,
            max_amount REAL NOT NULL DEFAULT 0,
            last_step INTEGER NOT NULL,
            PRIMARY KEY (sender, receiver)
        ) WITHOUT ROWID;

        CREATE TABLE node_neighbors (
            account TEXT NOT NULL,
            neighbor TEXT NOT NULL,
            PRIMARY KEY (account, neighbor)
        ) WITHOUT ROWID;

        CREATE TEMP TABLE current_step_neighbors (
            account TEXT NOT NULL,
            neighbor TEXT NOT NULL,
            PRIMARY KEY (account, neighbor)
        ) WITHOUT ROWID;
        """
    )


def iter_complete_step_batches():
    """Yield full step batches so same-step transactions never affect each other."""
    carry = None
    previous_step = None
    for chunk in pd.read_csv(DATA_FILE, usecols=READ_COLUMNS, chunksize=CHUNK_SIZE):
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
            carry = None
        if not chunk["step"].is_monotonic_increasing:
            raise ValueError("fraud_data.csv must be sorted by ascending step.")
        final_step = int(chunk["step"].iat[-1])
        complete_rows = chunk.loc[chunk["step"] != final_step]
        carry = chunk.loc[chunk["step"] == final_step].copy()
        for step, batch in complete_rows.groupby("step", sort=False):
            step = int(step)
            if previous_step is not None and step <= previous_step:
                raise ValueError("A step reappeared after a later step.")
            previous_step = step
            yield step, batch
    if carry is not None and not carry.empty:
        step = int(carry["step"].iat[0])
        if previous_step is not None and step <= previous_step:
            raise ValueError("Final step violates temporal ordering.")
        yield step, carry


def fetch_nodes(connection: sqlite3.Connection, accounts: list[str]):
    """Read the graph snapshot for accounts before the current step."""
    states = {}
    for start in range(0, len(accounts), 900):
        subset = accounts[start : start + 900]
        marks = ",".join("?" for _ in subset)
        query = (
            "SELECT account, in_degree, out_degree, weighted_in_degree, "
            "weighted_out_degree, unique_neighbors FROM nodes WHERE account IN ("
            + marks
            + ")"
        )
        states.update({row[0]: row[1:] for row in connection.execute(query, subset)})
    return states


def fetch_pair_states(connection: sqlite3.Connection, pairs: list[tuple[str, str]]):
    """Read directed relationship state, including reverse edges, before this step."""
    states = {}
    unique_pairs = list(dict.fromkeys(pairs))
    for start in range(0, len(unique_pairs), 450):
        subset = unique_pairs[start : start + 450]
        clauses = " OR ".join("(sender = ? AND receiver = ?)" for _ in subset)
        parameters = [value for pair in subset for value in pair]
        query = (
            "SELECT sender, receiver, edge_count, total_amount, max_amount, last_step "
            "FROM directed_pairs WHERE " + clauses
        )
        states.update({(row[0], row[1]): row[2:] for row in connection.execute(query, parameters)})
    return states


def node_arrays(accounts: list[str], states: dict):
    values = np.zeros((len(accounts), 5), dtype=np.float32)
    for index, account in enumerate(accounts):
        state = states.get(account)
        if state is not None:
            values[index] = state
    return values


def pair_arrays(pairs: list[tuple[str, str]], states: dict, current_step: int):
    count = np.zeros(len(pairs), dtype=np.float32)
    total = np.zeros(len(pairs), dtype=np.float32)
    maximum = np.zeros(len(pairs), dtype=np.float32)
    last_ago = np.full(len(pairs), -1, dtype=np.float32)
    for index, pair in enumerate(pairs):
        state = states.get(pair)
        if state is not None:
            count[index], total[index], maximum[index], last_step = state
            last_ago[index] = current_step - last_step
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return count, total, mean, maximum, last_ago


def recent_neighbor_counts(accounts: list[str], recent, current_step: int):
    """Return unique prior counterparties in strict 6 and 24-step windows."""
    values = {}
    for account in accounts:
        window_6, window_24 = set(), set()
        for event_step, neighbors in recent.get(account, ()):
            if event_step >= current_step - 6:
                window_6.update(neighbors)
            window_24.update(neighbors)
        values[account] = (len(window_6), len(window_24))
    return values


def purge_recent(recent, buckets, current_step, last_purged_step):
    """Discard state outside the 24-step window."""
    purge_until = current_step - 25
    for expired_step in range(last_purged_step + 1, purge_until + 1):
        for account in buckets.pop(expired_step, []):
            events = recent.get(account)
            if events and events[0][0] <= expired_step:
                events.popleft()
            if events is not None and not events:
                recent.pop(account, None)
    return max(last_purged_step, purge_until)


def add_recent_neighbors(by_account, recent, buckets, current_step):
    for account, neighbors in by_account.items():
        recent.setdefault(account, deque()).append((current_step, neighbors))
        buckets[current_step].append(account)


def count_new_neighbors(connection: sqlite3.Connection, batch: pd.DataFrame):
    """Find all-time unique counterparties added after this step's features emit."""
    directions = batch[["nameOrig", "nameDest"]].drop_duplicates()
    reverse = directions.rename(columns={"nameOrig": "nameDest", "nameDest": "nameOrig"})
    neighbors = pd.concat([directions, reverse], ignore_index=True).drop_duplicates()
    records = list(neighbors.itertuples(index=False, name=None))
    connection.execute("DELETE FROM current_step_neighbors")
    connection.executemany(
        "INSERT OR IGNORE INTO current_step_neighbors (account, neighbor) VALUES (?, ?)",
        records,
    )
    new_counts = Counter(
        dict(
            connection.execute(
                """
                SELECT current.account, COUNT(*)
                FROM current_step_neighbors AS current
                LEFT JOIN node_neighbors AS historical
                  ON current.account = historical.account
                 AND current.neighbor = historical.neighbor
                WHERE historical.account IS NULL
                GROUP BY current.account
                """
            ).fetchall()
        )
    )
    connection.execute(
        "INSERT OR IGNORE INTO node_neighbors (account, neighbor) "
        "SELECT account, neighbor FROM current_step_neighbors"
    )
    return new_counts


def update_graph_state(connection: sqlite3.Connection, batch: pd.DataFrame, current_step: int):
    """Apply a complete step to persistent graph state after feature generation."""
    new_neighbor_counts = count_new_neighbors(connection, batch)
    sender_stats = batch.groupby("nameOrig", sort=False)["amount"].agg(["size", "sum"])
    receiver_stats = batch.groupby("nameDest", sort=False)["amount"].agg(["size", "sum"])
    # Combine both roles before updating nodes so a node that sends and receives
    # within the same step receives each newly discovered neighbor only once.
    node_updates = {}
    for account, row in sender_stats.iterrows():
        node_updates[account] = [
            0,
            int(row["size"]),
            0.0,
            float(row["sum"]),
        ]
    for account, row in receiver_stats.iterrows():
        values = node_updates.setdefault(account, [0, 0, 0.0, 0.0])
        values[0] += int(row["size"])
        values[2] += float(row["sum"])
    node_records = [
        (account, *values, int(new_neighbor_counts.get(account, 0)))
        for account, values in node_updates.items()
    ]
    connection.executemany(
        """
        INSERT INTO nodes (
            account, in_degree, out_degree, weighted_in_degree,
            weighted_out_degree, unique_neighbors
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(account) DO UPDATE SET
            in_degree = in_degree + excluded.in_degree,
            out_degree = out_degree + excluded.out_degree,
            weighted_in_degree = weighted_in_degree + excluded.weighted_in_degree,
            weighted_out_degree = weighted_out_degree + excluded.weighted_out_degree,
            unique_neighbors = unique_neighbors + excluded.unique_neighbors
        """,
        node_records,
    )
    pair_stats = batch.groupby(["nameOrig", "nameDest"], sort=False)["amount"].agg(["size", "sum", "max"])
    pair_records = [
        (sender, receiver, int(row["size"]), float(row["sum"]), float(row["max"]), current_step)
        for (sender, receiver), row in pair_stats.iterrows()
    ]
    connection.executemany(
        """
        INSERT INTO directed_pairs (sender, receiver, edge_count, total_amount, max_amount, last_step)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(sender, receiver) DO UPDATE SET
            edge_count = edge_count + excluded.edge_count,
            total_amount = total_amount + excluded.total_amount,
            max_amount = MAX(max_amount, excluded.max_amount),
            last_step = excluded.last_step
        """,
        pair_records,
    )
    out_neighbors = {
        account: set(values)
        for account, values in batch.groupby("nameOrig", sort=False)["nameDest"]
    }
    in_neighbors = {
        account: set(values)
        for account, values in batch.groupby("nameDest", sort=False)["nameOrig"]
    }
    return out_neighbors, in_neighbors


def split_name_for_step(current_step: int, split_ranges: pd.DataFrame) -> str:
    for split_name, row in split_ranges.iterrows():
        if int(row.first_step) <= current_step <= int(row.last_step):
            return split_name
    raise ValueError(f"Step {current_step} is outside the temporal split ranges.")


def main():
    if not DATA_FILE.exists() or not SPLIT_SUMMARY_FILE.exists():
        raise FileNotFoundError("Create fraud_data.csv and temporal splits before graph features.")
    FEATURE_DIRECTORY.mkdir(exist_ok=True)
    output_files = {split: FEATURE_DIRECTORY / f"{split}_graph.csv" for split in ("train", "validation", "test")}
    for output_file in output_files.values():
        output_file.unlink(missing_ok=True)
    CACHE_FILE.unlink(missing_ok=True)
    handles = {split: path.open("w", encoding="utf-8", newline="") for split, path in output_files.items()}
    wrote_header = {split: False for split in output_files}
    output_rows = Counter()
    train_type_categories = set()
    split_ranges = pd.read_csv(SPLIT_SUMMARY_FILE).set_index("split")
    connection = sqlite3.connect(CACHE_FILE)
    create_history_database(connection)

    recent_out, recent_in = {}, {}
    out_buckets, in_buckets = defaultdict(list), defaultdict(list)
    last_out_purge = last_in_purge = -1

    for current_step, batch in iter_complete_step_batches():
        last_out_purge = purge_recent(recent_out, out_buckets, current_step, last_out_purge)
        last_in_purge = purge_recent(recent_in, in_buckets, current_step, last_in_purge)
        sender_accounts = batch["nameOrig"].tolist()
        receiver_accounts = batch["nameDest"].tolist()
        unique_accounts = list(dict.fromkeys([*sender_accounts, *receiver_accounts]))
        node_states = fetch_nodes(connection, unique_accounts)
        sender_nodes = node_arrays(sender_accounts, node_states)
        receiver_nodes = node_arrays(receiver_accounts, node_states)

        direct_pairs = list(zip(sender_accounts, receiver_accounts))
        reverse_pairs = list(zip(receiver_accounts, sender_accounts))
        pair_states = fetch_pair_states(connection, [*direct_pairs, *reverse_pairs])
        direct_count, direct_total, direct_mean, direct_max, direct_last_ago = pair_arrays(direct_pairs, pair_states, current_step)
        reverse_count, _, _, _, _ = pair_arrays(reverse_pairs, pair_states, current_step)

        out_windows = recent_neighbor_counts(unique_accounts, recent_out, current_step)
        in_windows = recent_neighbor_counts(unique_accounts, recent_in, current_step)
        sender_out_windows = np.asarray([out_windows[account] for account in sender_accounts], dtype=np.float32)
        sender_in_windows = np.asarray([in_windows[account] for account in sender_accounts], dtype=np.float32)
        receiver_out_windows = np.asarray([out_windows[account] for account in receiver_accounts], dtype=np.float32)
        receiver_in_windows = np.asarray([in_windows[account] for account in receiver_accounts], dtype=np.float32)

        sender_in, sender_out, sender_weighted_in, sender_weighted_out, sender_unique = sender_nodes.T[:5]
        receiver_in, receiver_out, receiver_weighted_in, receiver_weighted_out, receiver_unique = receiver_nodes.T[:5]
        output = pd.DataFrame(
            {
                "step": batch["step"].to_numpy(dtype=np.uint16, copy=False),
                "type": batch["type"].to_numpy(copy=False),
                "amount": batch["amount"].to_numpy(dtype=np.float32, copy=False),
                "sender_in_degree": sender_in,
                "sender_out_degree": sender_out,
                "sender_weighted_in_degree": sender_weighted_in,
                "sender_weighted_out_degree": sender_weighted_out,
                "receiver_in_degree": receiver_in,
                "receiver_out_degree": receiver_out,
                "receiver_weighted_in_degree": receiver_weighted_in,
                "receiver_weighted_out_degree": receiver_weighted_out,
                "sender_receiver_previous_edge_count": direct_count,
                "sender_receiver_previous_total_amount": direct_total,
                "sender_receiver_previous_mean_amount": direct_mean,
                "sender_receiver_previous_max_amount": direct_max,
                "sender_receiver_previous_last_interaction_steps_ago": direct_last_ago,
                "has_previous_sender_receiver_relationship": (direct_count > 0).astype(np.uint8),
                "receiver_sender_previous_edge_count": reverse_count,
                "has_previous_reverse_relationship": (reverse_count > 0).astype(np.uint8),
                "sender_previous_unique_neighbors": sender_unique,
                "receiver_previous_unique_neighbors": receiver_unique,
                "sender_in_out_degree_ratio": np.divide(sender_in, sender_out, out=np.zeros_like(sender_in), where=sender_out > 0),
                "receiver_in_out_degree_ratio": np.divide(receiver_in, receiver_out, out=np.zeros_like(receiver_in), where=receiver_out > 0),
                "sender_weighted_in_out_ratio": np.divide(sender_weighted_in, sender_weighted_out, out=np.zeros_like(sender_weighted_in), where=sender_weighted_out > 0),
                "receiver_weighted_in_out_ratio": np.divide(receiver_weighted_in, receiver_weighted_out, out=np.zeros_like(receiver_weighted_in), where=receiver_weighted_out > 0),
                "sender_fan_out_last_6_steps": sender_out_windows[:, 0],
                "sender_fan_out_last_24_steps": sender_out_windows[:, 1],
                "sender_fan_in_last_6_steps": sender_in_windows[:, 0],
                "sender_fan_in_last_24_steps": sender_in_windows[:, 1],
                "receiver_fan_out_last_6_steps": receiver_out_windows[:, 0],
                "receiver_fan_out_last_24_steps": receiver_out_windows[:, 1],
                "receiver_fan_in_last_6_steps": receiver_in_windows[:, 0],
                "receiver_fan_in_last_24_steps": receiver_in_windows[:, 1],
                TARGET: batch[TARGET].to_numpy(dtype=np.uint8, copy=False),
            }
        )
        split_name = split_name_for_step(current_step, split_ranges)
        output.to_csv(handles[split_name], header=not wrote_header[split_name], index=False)
        wrote_header[split_name] = True
        output_rows[split_name] += len(output)
        if split_name == "train":
            train_type_categories.update(output["type"].dropna().unique())

        # This is deliberately after all rows for step t were written.
        out_neighbors, in_neighbors = update_graph_state(connection, batch, current_step)
        add_recent_neighbors(out_neighbors, recent_out, out_buckets, current_step)
        add_recent_neighbors(in_neighbors, recent_in, in_buckets, current_step)
        connection.commit()
        if current_step % 25 == 0:
            print(f"Processed through step {current_step}.", flush=True)

    for handle in handles.values():
        handle.close()
    connection.close()
    CACHE_FILE.unlink(missing_ok=True)

    expected_columns = [*BASE_FEATURES, *GRAPH_FEATURES, TARGET]
    for split_name, output_file in output_files.items():
        with output_file.open(encoding="utf-8") as output_handle:
            header = output_handle.readline().rstrip("\n\r").split(",")
            written_rows = sum(1 for _ in output_handle)
        if header != expected_columns or written_rows != output_rows[split_name]:
            raise ValueError(f"Graph artifact validation failed for {split_name}.")

    metadata = {
        "source_dataset": "PAYSim",
        "base_features": BASE_FEATURES,
        "output/data/paysim/graph": GRAPH_FEATURES,
        "target": TARGET,
        "identifier_columns_used_for_graph_history_only": ["nameOrig", "nameDest"],
        "excluded_from_model": ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFlaggedFraud", "nameOrig", "nameDest"],
        "type_categories_fit_on_train": sorted(train_type_categories),
        "temporal_rule": "Every graph feature for step t uses only state from step < t. All step-t rows are emitted before step-t graph state is updated.",
        "same_step_isolation": True,
        "split_rows": dict(output_rows),
        "files": {split: str(path.name) for split, path in output_files.items()},
    }
    (FEATURE_DIRECTORY / "graph_feature_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Graph feature generation complete.")
    print(f"Rows by split: {dict(output_rows)}")
    print(f"Graph feature count: {len(GRAPH_FEATURES)}")


if __name__ == "__main__":
    main()
