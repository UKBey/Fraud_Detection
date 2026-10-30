import csv
from pathlib import Path
import tempfile
import unittest
from data_profiles import profile


class ProfileTest(unittest.TestCase):
    def test_paysim_uses_current_split_files(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "output/data/paysim/splits"
            path.mkdir(parents=True)
            for name, step in (("train", 1), ("validation", 2), ("test", 3)):
                (path / f"{name}.csv").write_text(f"step,isFraud,amount\n{step},0,20\n{step},1,30\n", encoding="utf-8")
            data = profile(temp, "paysim")
            self.assertEqual([row["transaction_count"] for row in data["splits"]], [2, 2, 2])
            self.assertEqual([row["fraud_count"] for row in data["timeline"]], [1, 1, 1])

    def test_ieee_temporal_split_and_daily_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "datasets/ieee_cis"
            path.mkdir(parents=True)
            with (path / "train_transaction.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["TransactionID", "isFraud", "TransactionDT"])
                for i in range(20):
                    writer.writerow([i, int(i % 5 == 0), i * 86400])
            data = profile(temp, "ieee_cis")
            self.assertEqual([row["transaction_count"] for row in data["splits"]], [14, 3, 3])
            self.assertEqual(sum(row["fraud_count"] for row in data["timeline"]), 4)
            self.assertEqual(len(data["timeline"]), 20)

    def test_elliptic_unknowns_and_periods(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "datasets/eliptic"
            path.mkdir(parents=True)
            with (path / "elliptic_txs_classes.csv").open("w", newline="", encoding="utf-8") as c, (path / "elliptic_txs_features.csv").open("w", encoding="utf-8") as f:
                writer = csv.writer(c)
                writer.writerow(["txId", "class"])
                for step in range(1, 50):
                    for j, label in enumerate(("1", "2", "unknown")):
                        tx = step * 10 + j
                        writer.writerow([tx, label]); f.write(f"{tx},{step},0\n")
            pre = profile(temp, "elliptic_pre")
            stress = profile(temp, "elliptic")
            self.assertEqual([row["transaction_count"] for row in pre["splits"]], [84, 18, 24])
            self.assertEqual(pre["splits"][2]["unknown_count"], 8)
            self.assertEqual(pre["splits"][2]["fraud_rate_percent"], 50)
            self.assertEqual([row["transaction_count"] for row in stress["splits"]], [102, 24, 21])
            self.assertEqual(stress["timeline"][-1]["step"], 49)


if __name__ == "__main__":
    unittest.main()
