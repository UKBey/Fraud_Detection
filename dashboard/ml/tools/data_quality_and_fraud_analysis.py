from collections import Counter, defaultdict
from pathlib import Path
import sqlite3

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_FILE = PROJECT_ROOT / "datasets/paysim/fraud_data.csv"
REPORTS_DIRECTORY = PROJECT_ROOT / "output/data/reports"


def main():
    REPORTS_DIRECTORY.mkdir(exist_ok=True)

    missing_values = Counter()
    data_types = {}
    seen_row_hashes = set()
    duplicate_rows = 0
    zero_amount_transactions = 0
    fraud_amounts = []
    step_metrics = defaultdict(lambda: {"transaction_count": 0, "fraud_count": 0})
    fraud_flag_relationship = Counter()

    account_database = REPORTS_DIRECTORY / "account_analysis.sqlite"
    connection = sqlite3.connect(account_database)
    connection.execute("DROP TABLE IF EXISTS accounts")
    connection.execute(
        "CREATE TABLE accounts (account TEXT PRIMARY KEY, sent INTEGER NOT NULL DEFAULT 0, received INTEGER NOT NULL DEFAULT 0)"
    )

    for chunk in pd.read_csv(DATA_FILE, chunksize=250_000):
        if not data_types:
            data_types = {column: str(data_type) for column, data_type in chunk.dtypes.items()}

        missing_values.update(chunk.isna().sum().astype(int).to_dict())
        zero_amount_transactions += int((chunk["amount"] == 0).sum())

        row_hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy()
        for row_hash in row_hashes:
            row_hash = int(row_hash)
            if row_hash in seen_row_hashes:
                duplicate_rows += 1
            else:
                seen_row_hashes.add(row_hash)

        fraud_amounts.extend(chunk.loc[chunk["isFraud"] == 1, "amount"].tolist())

        step_summary = chunk.groupby("step").agg(
            transaction_count=("isFraud", "size"),
            fraud_count=("isFraud", "sum"),
        )
        for step, row in step_summary.iterrows():
            step_metrics[int(step)]["transaction_count"] += int(row["transaction_count"])
            step_metrics[int(step)]["fraud_count"] += int(row["fraud_count"])

        fraud_flag_relationship.update(
            chunk.groupby(["isFraud", "isFlaggedFraud"]).size().to_dict()
        )

        sender_accounts = [(account,) for account in chunk["nameOrig"].dropna().unique()]
        receiver_accounts = [(account,) for account in chunk["nameDest"].dropna().unique()]
        connection.executemany(
            "INSERT INTO accounts (account, sent) VALUES (?, 1) ON CONFLICT(account) DO UPDATE SET sent = 1",
            sender_accounts,
        )
        connection.executemany(
            "INSERT INTO accounts (account, received) VALUES (?, 1) ON CONFLICT(account) DO UPDATE SET received = 1",
            receiver_accounts,
        )
        connection.commit()

    unique_senders = connection.execute(
        "SELECT COUNT(*) FROM accounts WHERE sent = 1"
    ).fetchone()[0]
    unique_receivers = connection.execute(
        "SELECT COUNT(*) FROM accounts WHERE received = 1"
    ).fetchone()[0]
    sender_receiver_accounts = connection.execute(
        "SELECT COUNT(*) FROM accounts WHERE sent = 1 AND received = 1"
    ).fetchone()[0]
    connection.close()

    missing_values_report = pd.DataFrame(
        {
            "column": list(data_types),
            "data_type": [data_types[column] for column in data_types],
            "missing_value_count": [missing_values[column] for column in data_types],
        }
    )
    missing_values_report.to_csv(
        REPORTS_DIRECTORY / "data_quality_report.csv", index=False
    )

    fraud_amount_distribution = pd.Series(fraud_amounts, name="fraud_amount").describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    ).rename_axis("metric").reset_index(name="value")
    fraud_amount_distribution.to_csv(
        REPORTS_DIRECTORY / "fraud_amount_distribution.csv", index=False
    )

    fraud_by_step = pd.DataFrame.from_dict(
        step_metrics, orient="index"
    ).rename_axis("step").reset_index()
    fraud_by_step["fraud_rate_percent"] = (
        fraud_by_step["fraud_count"] / fraud_by_step["transaction_count"] * 100
    ).round(4)
    fraud_by_step.sort_values("step").to_csv(
        REPORTS_DIRECTORY / "fraud_by_step.csv", index=False
    )

    fraud_by_step = fraud_by_step.sort_values("step")
    top_fraud_steps = fraud_by_step.nlargest(10, "fraud_count")
    top_fraud_rate_steps = fraud_by_step.nlargest(10, "fraud_rate_percent")

    figure, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(
        fraud_by_step["step"],
        fraud_by_step["fraud_count"],
        color="crimson",
        linewidth=1.5,
    )
    axes[0].set_title("Fraud Transactions Over Time")
    axes[0].set_ylabel("Fraud transaction count")
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        fraud_by_step["step"],
        fraud_by_step["fraud_rate_percent"],
        color="navy",
        linewidth=1.5,
    )
    axes[1].set_title("Fraud Rate Over Time")
    axes[1].set_xlabel("Time step")
    axes[1].set_ylabel("Fraud rate (%)")
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(REPORTS_DIRECTORY / "fraud_over_time.png", dpi=150)
    plt.close(figure)

    fraud_flag_report = pd.DataFrame(
        [
            {"isFraud": fraud, "isFlaggedFraud": flagged, "transaction_count": count}
            for (fraud, flagged), count in sorted(fraud_flag_relationship.items())
        ]
    )
    fraud_flag_report.to_csv(
        REPORTS_DIRECTORY / "fraud_flag_relationship.csv", index=False
    )

    detailed_report = f"""
Data Quality and Fraud Analysis Report
{'=' * 45}

Missing values by column:
{missing_values_report.to_string(index=False)}

Duplicate rows (full-row hash check): {duplicate_rows:,}
Zero-amount transactions: {zero_amount_transactions:,}

Unique sender accounts (nameOrig): {unique_senders:,}
Unique receiver accounts (nameDest): {unique_receivers:,}
Accounts that were both sender and receiver: {sender_receiver_accounts:,}

Fraud amount distribution:
{fraud_amount_distribution.to_string(index=False)}

Top 10 time steps by fraud transaction count:
{top_fraud_steps.to_string(index=False)}

Top 10 time steps by fraud rate:
{top_fraud_rate_steps.to_string(index=False)}

isFraud and isFlaggedFraud relationship:
{fraud_flag_report.to_string(index=False)}

Detailed CSV files:
- data_quality_report.csv
- fraud_amount_distribution.csv
- fraud_by_step.csv
- fraud_flag_relationship.csv
- fraud_over_time.png
"""

    analysis_report_file = REPORTS_DIRECTORY / "tools.data_quality_and_fraud_analysis.txt"
    analysis_report_file.write_text(detailed_report, encoding="utf-8")
    print(detailed_report)
    print(f"Detailed analysis saved to: {analysis_report_file}")


if __name__ == "__main__":
    main()
