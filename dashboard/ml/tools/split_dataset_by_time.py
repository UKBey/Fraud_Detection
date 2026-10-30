from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_FILE = PROJECT_ROOT / "datasets/paysim/fraud_data.csv"
SPLITS_DIRECTORY = PROJECT_ROOT / "output/data/paysim/splits"
CHUNK_SIZE = 250_000


def get_time_step_splits():
    all_steps = set()

    for chunk in pd.read_csv(DATA_FILE, usecols=["step"], chunksize=CHUNK_SIZE):
        all_steps.update(chunk["step"].unique())

    sorted_steps = sorted(all_steps)
    train_end = int(len(sorted_steps) * 0.70)
    validation_end = int(len(sorted_steps) * 0.85)

    return {
        "train": set(sorted_steps[:train_end]),
        "validation": set(sorted_steps[train_end:validation_end]),
        "test": set(sorted_steps[validation_end:]),
    }


def main():
    SPLITS_DIRECTORY.mkdir(exist_ok=True)
    split_steps = get_time_step_splits()
    output_files = {
        split_name: SPLITS_DIRECTORY / f"{split_name}.csv"
        for split_name in split_steps
    }

    for output_file in output_files.values():
        output_file.unlink(missing_ok=True)

    split_metrics = {
        split_name: {"transaction_count": 0, "fraud_count": 0}
        for split_name in split_steps
    }

    for chunk in pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE):
        for split_name, steps in split_steps.items():
            split_chunk = chunk.loc[chunk["step"].isin(steps)]
            if split_chunk.empty:
                continue

            split_chunk.to_csv(
                output_files[split_name],
                mode="a",
                index=False,
                header=not output_files[split_name].exists(),
            )
            split_metrics[split_name]["transaction_count"] += len(split_chunk)
            split_metrics[split_name]["fraud_count"] += int(split_chunk["isFraud"].sum())

    split_summary = pd.DataFrame.from_dict(split_metrics, orient="index").rename_axis(
        "split"
    ).reset_index()
    split_summary["fraud_rate_percent"] = (
        split_summary["fraud_count"] / split_summary["transaction_count"] * 100
    ).round(4)
    split_summary["first_step"] = [min(split_steps[name]) for name in split_summary["split"]]
    split_summary["last_step"] = [max(split_steps[name]) for name in split_summary["split"]]
    split_summary["step_count"] = [len(split_steps[name]) for name in split_summary["split"]]
    split_summary.to_csv(SPLITS_DIRECTORY / "split_summary.csv", index=False)

    print("Time-based data split complete.")
    print(split_summary.to_string(index=False))
    print(f"\nFiles saved to: {SPLITS_DIRECTORY}")


if __name__ == "__main__":
    main()
