"""Download the labelled IEEE-CIS competition transaction file with Kaggle credentials."""
from pathlib import Path
import shutil

import kagglehub

ROOT = Path(__file__).resolve().parent.parent
DESTINATION = ROOT / "datasets/ieee_cis"


def main():
    target = DESTINATION / "train_transaction.csv"
    if target.exists():
        print(f"Existing file preserved: {target}")
        return
    DESTINATION.mkdir(parents=True, exist_ok=True)
    downloaded = Path(kagglehub.competition_download("ieee-fraud-detection", path="train_transaction.csv", output_dir=str(DESTINATION)))
    if downloaded.is_file() and downloaded != target:
        shutil.copy2(downloaded, target)
    if not target.is_file():
        raise FileNotFoundError(f"Downloaded file not found: {target}")
    print(f"IEEE-CIS file ready: {target}")


if __name__ == "__main__":
    main()
