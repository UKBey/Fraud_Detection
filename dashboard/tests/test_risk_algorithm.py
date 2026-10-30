import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from rules.risk_algorithm import fit_reference, risk_scores, fit_supervised, supervised_scores
from rules.train_risk_algorithm import train

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dashboard"))
from analysis import analyze


class RiskTest(unittest.TestCase):
    def test_supervised_evidence_learns_both_directions_and_missing(self):
        normal = np.array([[-5., 1.], [5., 1.]] * 100, dtype=np.float32)
        fraud = np.array([[0., np.nan]] * 100, dtype=np.float32)
        values = np.concatenate([normal, fraud])
        labels = np.array([0] * len(normal) + [1] * len(fraud))
        model = fit_supervised(values, labels)
        scores = supervised_scores(np.array([[0., np.nan], [-5., 1.], [5., 1.]], dtype=np.float32), model)
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[0], scores[2])
        self.assertTrue(np.all((scores >= 0) & (scores <= 1)))

    def test_scoring_and_missing(self):
        reference = fit_reference([[1, 5, np.nan], [1, 6, np.nan], [1, 7, np.nan]])
        values = risk_scores([[1, 6, np.nan], [10, 100, np.nan], [np.nan, np.nan, np.nan]], reference)
        self.assertLess(values[0], values[1])
        self.assertEqual(values[2], 0)
        self.assertTrue(np.all((values >= 0) & (values <= 1)))

    def test_all_dataset_adapters_and_no_test_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits = root / "output/data/paysim/splits"
            splits.mkdir(parents=True)
            for name, start in (("train", 0), ("validation", 20), ("test", 40)):
                pd.DataFrame({"step": range(start, start + 20), "type": ["PAYMENT"] * 20, "amount": np.arange(20) + 1, "oldbalanceOrg": np.arange(20) * 2 + 10, "isFraud": [int(i % 5 == 0) for i in range(20)]}).to_csv(splits / f"{name}.csv", index=False)
            ieee = root / "datasets/ieee_cis"
            ieee.mkdir(parents=True)
            pd.DataFrame({"TransactionID": range(100), "TransactionDT": range(100), "TransactionAmt": np.arange(100) + 1, "ProductCD": ["W"] * 100, "C1": np.arange(100) % 7, "isFraud": [int(i % 5 == 0) for i in range(100)]}).to_csv(ieee / "train_transaction.csv", index=False)
            elliptic = root / "datasets/eliptic"
            elliptic.mkdir(parents=True)
            with (elliptic / "elliptic_txs_features.csv").open("w", newline="") as f, (elliptic / "elliptic_txs_classes.csv").open("w", newline="") as c, (elliptic / "elliptic_txs_edgelist.csv").open("w", newline="") as e:
                fw, cw, ew = csv.writer(f), csv.writer(c), csv.writer(e)
                cw.writerow(["txId", "class"]); ew.writerow(["txId1", "txId2"])
                for step in range(1, 50):
                    for j in range(4):
                        tx = step * 10 + j
                        fw.writerow([tx, step] + [float((j + i) % 7) for i in range(165)])
                        cw.writerow([tx, "1" if j == 0 else "2" if j < 3 else "unknown"])
                        if j: ew.writerow([tx - 1, tx])
            for dataset in ("paysim", "ieee_cis", "elliptic", "elliptic_pre"):
                with self.subTest(dataset=dataset):
                    out = root / dataset
                    metrics = json.loads(train(out, dataset, root).read_text(encoding="utf-8"))
                    config = json.loads((out / "risk_config.json").read_text(encoding="utf-8"))
                    self.assertLess(config["splits"]["validation"]["last_step"], config["splits"]["test"]["first_step"])
                    self.assertFalse(metrics["threshold_was_optimized_on_test"])
                    actual = analyze(out / "test_predictions.csv", metrics["frozen_validation_threshold"], time_bucket=1)
                    self.assertEqual((actual["tp"], actual["fp"], actual["fn"]), (metrics["true_positives"], metrics["false_positives"], metrics["false_negatives"]))
                    if dataset.startswith("elliptic"):
                        self.assertEqual(metrics["test_rows"], 24 if dataset == "elliptic_pre" else 21)
            old_model = json.loads((root / "paysim/risk_model.json").read_text())
            manual = root / "manual"
            manual_metrics = json.loads(train(manual, "paysim", root, threshold=0.8).read_text(encoding="utf-8"))
            manual_config = json.loads((manual / "risk_config.json").read_text(encoding="utf-8"))
            self.assertEqual(manual_metrics["decision_threshold"], 0.8)
            self.assertEqual(manual_config["parameters"]["threshold_source"], "manual")
            self.assertNotIn("frozen_validation_threshold", manual_metrics)
            calculated = analyze(manual / "test_predictions.csv", 0.8)
            self.assertEqual((calculated["tp"], calculated["fp"], calculated["fn"]), (manual_metrics["true_positives"], manual_metrics["false_positives"], manual_metrics["false_negatives"]))
            test = pd.read_csv(splits / "test.csv")
            test["amount"] *= 10000
            test.to_csv(splits / "test.csv", index=False)
            train(root / "paysim_again", "paysim", root)
            self.assertEqual(old_model, json.loads((root / "paysim_again/risk_model.json").read_text()))


if __name__ == "__main__":
    unittest.main()
