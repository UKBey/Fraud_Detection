"""Build leakage-free, step-level behavioral features for PAYSim transactions."""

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
FEATURE_DIRECTORY = PROJECT_ROOT / "output/data/paysim/behavioral"
CACHE_FILE = FEATURE_DIRECTORY / "behavioral_history_cache.sqlite"
CHUNK_SIZE = 250_000

# Identifiers are read only to aggregate past behavior and are never written as model features.
READ_COLUMNS = ["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]
BASE_FEATURES = ["step", "type", "amount"]
BEHAVIORAL_FEATURES = [
    "sender_previous_transaction_count",
    "sender_previous_total_amount_sent",
    "sender_previous_mean_amount_sent",
    "sender_previous_max_amount_sent",
    "sender_previous_unique_receivers",
    "sender_time_since_last_transaction",
    "receiver_previous_transaction_count",
    "receiver_previous_total_amount_received",
    "receiver_previous_mean_amount_received",
    "receiver_previous_max_amount_received",
    "receiver_previous_unique_senders",
    "receiver_time_since_last_transaction",
    "sender_transactions_last_1_step",
    "sender_transactions_last_6_steps",
    "sender_transactions_last_24_steps",
    "receiver_transactions_last_1_step",
    "receiver_transactions_last_6_steps",
    "receiver_transactions_last_24_steps",
    "sender_amount_vs_historical_mean",
    "receiver_amount_vs_historical_mean",
]
MODEL_NUMERICAL_FEATURES = ["step", "amount", *BEHAVIORAL_FEATURES]
TARGET = "isFraud"


def create_history_database(connection: sqlite3.Connection):
    """Create disk-backed state so full history does not need to remain in RAM."""
    connection.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;
        PRAGMA cache_size = -200000;

        CREATE TABLE accounts (
            account TEXT PRIMARY KEY,
            sender_count INTEGER NOT NULL DEFAULT 0,
            sender_total REAL NOT NULL DEFAULT 0,
            sender_max REAL NOT NULL DEFAULT 0,
            sender_unique_receivers INTEGER NOT NULL DEFAULT 0,
            sender_last_step INTEGER,
            receiver_count INTEGER NOT NULL DEFAULT 0,
            receiver_total REAL NOT NULL DEFAULT 0,
            receiver_max REAL NOT NULL DEFAULT 0,
            receiver_unique_senders INTEGER NOT NULL DEFAULT 0,
            receiver_last_step INTEGER
        ) WITHOUT ROWID;

        CREATE TABLE counterpart_pairs (
            sender TEXT NOT NULL,
            receiver TEXT NOT NULL,
            PRIMARY KEY (sender, receiver)
        ) WITHOUT ROWID;

        CREATE TEMP TABLE current_step_pairs (
            sender TEXT NOT NULL,
            receiver TEXT NOT NULL,
            PRIMARY KEY (sender, receiver)
        ) WITHOUT ROWID;
        """
    )


def iter_complete_step_batches():
    """Yield complete same-step batches, even when a step crosses CSV chunks."""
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
                raise ValueError("A step reappeared after later data; temporal ordering is invalid.")
            previous_step = step
            yield step, batch

    if carry is not None and not carry.empty:
        step = int(carry["step"].iat[0])
        if previous_step is not None and step <= previous_step:
            raise ValueError("Final step violates temporal ordering.")
        yield step, carry


def fetch_states(connection: sqlite3.Connection, accounts: list[str], role: str):
    """Fetch historical role-specific state for accounts before the current step."""
    if role == "sender":
        columns = (
            "account, sender_count, sender_total, sender_max, "
            "sender_unique_receivers, sender_last_step"
        )
    else:
        columns = (
            "account, receiver_count, receiver_total, receiver_max, "
            "receiver_unique_senders, receiver_last_step"
        )

    states = {}
    for start in range(0, len(accounts), 900):
        subset = accounts[start : start + 900]
        placeholders = ",".join("?" for _ in subset)
        query = f"SELECT {columns} FROM accounts WHERE account IN ({placeholders})"
        states.update({row[0]: row[1:] for row in connection.execute(query, subset)})
    return states


def purge_expired_activity(recent, step_buckets, current_step, last_purged_step):
    """Keep only events from the previous 24 steps in RAM."""
    purge_until = current_step - 25
    for expired_step in range(last_purged_step + 1, purge_until + 1):
        for account in step_buckets.pop(expired_step, []):
            events = recent.get(account)
            if events and events[0][0] <= expired_step:
                events.popleft()
            if events is not None and not events:
                recent.pop(account, None)
    return max(last_purged_step, purge_until)


def recent_activity(accounts: list[str], recent, current_step):
    """Return count features over strict prior-step windows for each account."""
    values = {}
    for account in accounts:
        last_1 = last_6 = last_24 = 0
        for event_step, count in recent.get(account, ()):
            # Current-step events are never present because updates happen after features.
            if event_step == current_step - 1:
                last_1 += count
            if event_step >= current_step - 6:
                last_6 += count
            last_24 += count
        values[account] = (last_1, last_6, last_24)
    return values


def add_recent_activity(aggregated_counts, recent, step_buckets, current_step):
    for account, count in aggregated_counts.items():
        recent.setdefault(account, deque()).append((current_step, int(count)))
        step_buckets[current_step].append(account)


def prepare_current_pairs(connection: sqlite3.Connection, batch: pd.DataFrame):
    """Identify counterpart pairs that existed before, not during, this step."""
    pairs = batch[["nameOrig", "nameDest"]].drop_duplicates()
    pair_records = list(pairs.itertuples(index=False, name=None))
    connection.execute("DELETE FROM current_step_pairs")
    connection.executemany(
        "INSERT OR IGNORE INTO current_step_pairs (sender, receiver) VALUES (?, ?)",
        pair_records,
    )
    new_pairs = connection.execute(
        """
        SELECT current.sender, current.receiver
        FROM current_step_pairs AS current
        LEFT JOIN counterpart_pairs AS historical
          ON current.sender = historical.sender
         AND current.receiver = historical.receiver
        WHERE historical.sender IS NULL
        """
    ).fetchall()
    connection.execute(
        "INSERT OR IGNORE INTO counterpart_pairs (sender, receiver) "
        "SELECT sender, receiver FROM current_step_pairs"
    )
    return Counter(sender for sender, _ in new_pairs), Counter(
        receiver for _, receiver in new_pairs
    )


def update_account_state(
    connection: sqlite3.Connection,
    batch: pd.DataFrame,
    current_step: int,
    sender_new_pairs: Counter,
    receiver_new_pairs: Counter,
):
    """Apply all current-step aggregates only after emitting feature rows."""
    sender_stats = batch.groupby("nameOrig", sort=False)["amount"].agg(["size", "sum", "max"])
    receiver_stats = batch.groupby("nameDest", sort=False)["amount"].agg(["size", "sum", "max"])

    sender_records = [
        (
            account,
            int(row["size"]),
            float(row["sum"]),
            float(row["max"]),
            int(sender_new_pairs.get(account, 0)),
            current_step,
        )
        for account, row in sender_stats.iterrows()
    ]
    receiver_records = [
        (
            account,
            int(row["size"]),
            float(row["sum"]),
            float(row["max"]),
            int(receiver_new_pairs.get(account, 0)),
            current_step,
        )
        for account, row in receiver_stats.iterrows()
    ]

    connection.executemany(
        """
        INSERT INTO accounts (
            account, sender_count, sender_total, sender_max,
            sender_unique_receivers, sender_last_step
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(account) DO UPDATE SET
            sender_count = sender_count + excluded.sender_count,
            sender_total = sender_total + excluded.sender_total,
            sender_max = MAX(sender_max, excluded.sender_max),
            sender_unique_receivers = sender_unique_receivers + excluded.sender_unique_receivers,
            sender_last_step = excluded.sender_last_step
        """,
        sender_records,
    )
    connection.executemany(
        """
        INSERT INTO accounts (
            account, receiver_count, receiver_total, receiver_max,
            receiver_unique_senders, receiver_last_step
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(account) DO UPDATE SET
            receiver_count = receiver_count + excluded.receiver_count,
            receiver_total = receiver_total + excluded.receiver_total,
            receiver_max = MAX(receiver_max, excluded.receiver_max),
            receiver_unique_senders = receiver_unique_senders + excluded.receiver_unique_senders,
            receiver_last_step = excluded.receiver_last_step
        """,
        receiver_records,
    )
    return sender_stats["size"].to_dict(), receiver_stats["size"].to_dict()


def state_arrays(accounts, states, current_step):
    count = np.zeros(len(accounts), dtype=np.float32)
    total = np.zeros(len(accounts), dtype=np.float32)
    maximum = np.zeros(len(accounts), dtype=np.float32)
    unique = np.zeros(len(accounts), dtype=np.float32)
    time_since = np.full(len(accounts), -1, dtype=np.float32)

    for index, account in enumerate(accounts):
        state = states.get(account)
        if state is None:
            continue
        count[index], total[index], maximum[index], unique[index], last_step = state
        if last_step is not None:
            time_since[index] = current_step - last_step

    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return count, total, mean, maximum, unique, time_since


def split_name_for_step(current_step: int, split_ranges: pd.DataFrame):
    for split_name, row in split_ranges.iterrows():
        if int(row.first_step) <= current_step <= int(row.last_step):
            return split_name
    raise ValueError(f"Step {current_step} does not belong to a temporal split.")


def main():
    if not DATA_FILE.exists() or not SPLIT_SUMMARY_FILE.exists():
        raise FileNotFoundError("Create fraud_data.csv and time_splits before building features.")

    FEATURE_DIRECTORY.mkdir(exist_ok=True)
    output_files = {
        split: FEATURE_DIRECTORY / f"{split}_behavioral.csv"
        for split in ("train", "validation", "test")
    }
    for output_file in output_files.values():
        output_file.unlink(missing_ok=True)
    output_handles = {
        split: output_file.open("w", encoding="utf-8", newline="")
        for split, output_file in output_files.items()
    }
    CACHE_FILE.unlink(missing_ok=True)

    split_ranges = pd.read_csv(SPLIT_SUMMARY_FILE).set_index("split")
    connection = sqlite3.connect(CACHE_FILE)
    create_history_database(connection)

    sender_recent, receiver_recent = {}, {}
    sender_buckets, receiver_buckets = defaultdict(list), defaultdict(list)
    last_sender_purge = last_receiver_purge = -1
    has_header = {split: False for split in output_files}
    output_rows = Counter()
    train_type_categories = set()

    for current_step, batch in iter_complete_step_batches():
        last_sender_purge = purge_expired_activity(
            sender_recent, sender_buckets, current_step, last_sender_purge
        )
        last_receiver_purge = purge_expired_activity(
            receiver_recent, receiver_buckets, current_step, last_receiver_purge
        )

        sender_accounts = batch["nameOrig"].tolist()
        receiver_accounts = batch["nameDest"].tolist()
        unique_senders = list(dict.fromkeys(sender_accounts))
        unique_receivers = list(dict.fromkeys(receiver_accounts))
        sender_states = fetch_states(connection, unique_senders, "sender")
        receiver_states = fetch_states(connection, unique_receivers, "receiver")
        sender_activity = recent_activity(unique_senders, sender_recent, current_step)
        receiver_activity = recent_activity(unique_receivers, receiver_recent, current_step)

        sender_count, sender_total, sender_mean, sender_max, sender_unique, sender_since = (
            state_arrays(sender_accounts, sender_states, current_step)
        )
        receiver_count, receiver_total, receiver_mean, receiver_max, receiver_unique, receiver_since = (
            state_arrays(receiver_accounts, receiver_states, current_step)
        )
        sender_windows = np.asarray(
            [sender_activity[account] for account in sender_accounts], dtype=np.float32
        )
        receiver_windows = np.asarray(
            [receiver_activity[account] for account in receiver_accounts], dtype=np.float32
        )
        amounts = batch["amount"].to_numpy(dtype=np.float32, copy=False)
        sender_amount_ratio = np.divide(
            amounts,
            sender_mean,
            out=np.zeros_like(amounts),
            where=sender_mean > 0,
        )
        receiver_amount_ratio = np.divide(
            amounts,
            receiver_mean,
            out=np.zeros_like(amounts),
            where=receiver_mean > 0,
        )

        output = pd.DataFrame(
            {
                "step": batch["step"].to_numpy(dtype=np.uint16, copy=False),
                "type": batch["type"].to_numpy(copy=False),
                "amount": amounts,
                "sender_previous_transaction_count": sender_count,
                "sender_previous_total_amount_sent": sender_total,
                "sender_previous_mean_amount_sent": sender_mean,
                "sender_previous_max_amount_sent": sender_max,
                "sender_previous_unique_receivers": sender_unique,
                "sender_time_since_last_transaction": sender_since,
                "receiver_previous_transaction_count": receiver_count,
                "receiver_previous_total_amount_received": receiver_total,
                "receiver_previous_mean_amount_received": receiver_mean,
                "receiver_previous_max_amount_received": receiver_max,
                "receiver_previous_unique_senders": receiver_unique,
                "receiver_time_since_last_transaction": receiver_since,
                "sender_transactions_last_1_step": sender_windows[:, 0],
                "sender_transactions_last_6_steps": sender_windows[:, 1],
                "sender_transactions_last_24_steps": sender_windows[:, 2],
                "receiver_transactions_last_1_step": receiver_windows[:, 0],
                "receiver_transactions_last_6_steps": receiver_windows[:, 1],
                "receiver_transactions_last_24_steps": receiver_windows[:, 2],
                "sender_amount_vs_historical_mean": sender_amount_ratio,
                "receiver_amount_vs_historical_mean": receiver_amount_ratio,
                TARGET: batch[TARGET].to_numpy(dtype=np.uint8, copy=False),
            }
        )
        split_name = split_name_for_step(current_step, split_ranges)
        output.to_csv(
            output_handles[split_name],
            header=not has_header[split_name],
            index=False,
        )
        has_header[split_name] = True
        output_rows[split_name] += len(output)
        if split_name == "train":
            train_type_categories.update(output["type"].dropna().unique())

        # Current-step records are incorporated only after all rows at this step have features.
        sender_new_pairs, receiver_new_pairs = prepare_current_pairs(connection, batch)
        sender_step_counts, receiver_step_counts = update_account_state(
            connection,
            batch,
            current_step,
            sender_new_pairs,
            receiver_new_pairs,
        )
        add_recent_activity(
            sender_step_counts, sender_recent, sender_buckets, current_step
        )
        add_recent_activity(
            receiver_step_counts, receiver_recent, receiver_buckets, current_step
        )
        connection.commit()
        if current_step % 25 == 0:
            print(f"Processed through step {current_step}.", flush=True)

    for output_handle in output_handles.values():
        output_handle.close()
    connection.close()
    CACHE_FILE.unlink(missing_ok=True)

    expected_columns = [*BASE_FEATURES, *BEHAVIORAL_FEATURES, TARGET]
    for split_name, output_file in output_files.items():
        with output_file.open(encoding="utf-8") as feature_file:
            header = feature_file.readline().rstrip("\n\r").split(",")
            written_rows = sum(1 for _ in feature_file)
        if header != expected_columns:
            raise ValueError(f"{split_name} feature file has an invalid header.")
        if written_rows != output_rows[split_name]:
            raise ValueError(
                f"{split_name} feature row count mismatch: "
                f"expected {output_rows[split_name]}, wrote {written_rows}."
            )

    metadata = {
        "source_dataset": "PAYSim",
        "base_features": BASE_FEATURES,
        "output/data/paysim/behavioral": BEHAVIORAL_FEATURES,
        "model_numerical_features": MODEL_NUMERICAL_FEATURES,
        "target": TARGET,
        "identifier_columns_used_for_history_only": ["nameOrig", "nameDest"],
        "excluded_from_model": [
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "isFlaggedFraud",
            "nameOrig",
            "nameDest",
        ],
        "type_categories_fit_on_train": sorted(train_type_categories),
        "temporal_rule": "Every feature for step t uses only transactions with step < t. All rows at step t are emitted before step-t history is updated.",
        "split_rows": dict(output_rows),
        "files": {split: str(file_path.name) for split, file_path in output_files.items()},
    }
    (FEATURE_DIRECTORY / "behavioral_feature_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("Behavioral feature generation complete.")
    print(f"Feature directory: {FEATURE_DIRECTORY}")
    print(f"Rows by split: {dict(output_rows)}")
    print(f"Behavioral feature count: {len(BEHAVIORAL_FEATURES)}")


if __name__ == "__main__":
    main()
