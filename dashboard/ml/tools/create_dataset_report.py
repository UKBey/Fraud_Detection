from collections import defaultdict
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_FILE = PROJECT_ROOT / "datasets/paysim/fraud_data.csv"
REPORTS_DIRECTORY = PROJECT_ROOT / "output/data/reports"
TEXT_REPORT_FILE = REPORTS_DIRECTORY / "fraud_report.txt"
TYPE_REPORT_FILE = REPORTS_DIRECTORY / "fraud_type_report.csv"


def main():
    REPORTS_DIRECTORY.mkdir(exist_ok=True)

    total_transactions = total_fraud = total_flagged = 0
    total_amount = 0.0
    min_amount, max_amount = float("inf"), 0.0
    min_step, max_step = float("inf"), 0
    transaction_types = defaultdict(
        lambda: {"transaction_count": 0, "fraud_count": 0, "total_amount": 0.0}
    )

    for chunk in pd.read_csv(DATA_FILE, chunksize=250_000):
        total_transactions += len(chunk)
        total_fraud += int(chunk["isFraud"].sum())
        total_flagged += int(chunk["isFlaggedFraud"].sum())
        total_amount += chunk["amount"].sum()
        min_amount = min(min_amount, chunk["amount"].min())
        max_amount = max(max_amount, chunk["amount"].max())
        min_step = min(min_step, chunk["step"].min())
        max_step = max(max_step, chunk["step"].max())

        summary = chunk.groupby("type").agg(
            transaction_count=("isFraud", "size"),
            fraud_count=("isFraud", "sum"),
            total_amount=("amount", "sum"),
        )

        for transaction_type, row in summary.iterrows():
            transaction_types[transaction_type]["transaction_count"] += int(
                row["transaction_count"]
            )
            transaction_types[transaction_type]["fraud_count"] += int(row["fraud_count"])
            transaction_types[transaction_type]["total_amount"] += float(row["total_amount"])

    type_report = pd.DataFrame.from_dict(
        transaction_types, orient="index"
    ).reset_index(names="transaction_type")
    type_report["fraud_rate_percent"] = (
        type_report["fraud_count"] / type_report["transaction_count"] * 100
    ).round(4)
    type_report["average_transaction_amount"] = (
        type_report["total_amount"] / type_report["transaction_count"]
    ).round(2)
    type_report = type_report.sort_values("fraud_rate_percent", ascending=False)
    type_report.to_csv(TYPE_REPORT_FILE, index=False, encoding="utf-8-sig")

    fraud_rate = total_fraud / total_transactions * 100
    flagged_rate = total_flagged / total_transactions * 100
    fraud_flagged_rate = total_flagged / total_fraud * 100 if total_fraud else 0

    report = f"""
PAYSim Fraud Dataset Report
{'=' * 45}

Total transactions             : {total_transactions:,}
Fraudulent transactions        : {total_fraud:,}
Fraud rate                     : {fraud_rate:.4f}%

Flagged transactions           : {total_flagged:,}
Flagged transaction rate       : {flagged_rate:.4f}%
Flagged fraud rate             : {fraud_flagged_rate:.4f}%

Total transaction amount       : {total_amount:,.2f}
Average transaction amount     : {total_amount / total_transactions:,.2f}
Minimum / maximum amount       : {min_amount:,.2f} / {max_amount:,.2f}
Time-step range                : {min_step} - {max_step}

Breakdown by transaction type:
{type_report.to_string(index=False)}
"""

    print(report)
    TEXT_REPORT_FILE.write_text(report, encoding="utf-8")
    print(f"\nText report saved: {TEXT_REPORT_FILE}")
    print(f"Type report saved: {TYPE_REPORT_FILE}")


if __name__ == "__main__":
    main()
