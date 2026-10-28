from pathlib import Path
import shutil

import kagglehub


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_HANDLE = "ealaxi/paysim1"
TARGET_FILE = PROJECT_ROOT / "fraud_data.csv"


def main():
    download_directory = Path(kagglehub.dataset_download(DATASET_HANDLE))
    source_file = next(download_directory.rglob("*.csv"))
    shutil.copy2(source_file, TARGET_FILE)
    print(f"Dataset ready: {TARGET_FILE}")


if __name__ == "__main__":
    main()
