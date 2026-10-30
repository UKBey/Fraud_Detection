import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import sys

import numpy as np
from legacy.train_elliptic import train, load_data
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dashboard"))
from analysis import analyze


class EllipticTest(unittest.TestCase):
    def test_models_and_unknown_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with (root / "elliptic_txs_features.csv").open("w", newline="", encoding="utf-8") as f, \
                 (root / "elliptic_txs_classes.csv").open("w", newline="", encoding="utf-8") as c, \
                 (root / "elliptic_txs_edgelist.csv").open("w", newline="", encoding="utf-8") as e:
                fw, cw, ew = csv.writer(f), csv.writer(c), csv.writer(e)
                cw.writerow(["txId", "class"])
                ew.writerow(["txId1", "txId2"])
                for step in range(1, 50):
                    for j in range(6):
                        tx = step * 10 + j
                        fw.writerow([tx, step] + [float((j + i) % 7) for i in range(165)])
                        cw.writerow([tx, "1" if j == 0 else "2" if j < 4 else "unknown"])
                        if j:
                            ew.writerow([tx - 1, tx])
            frame, edges = load_data(root)
            self.assertEqual(len(frame), 294)
            self.assertTrue(np.all(frame.step.to_numpy()[edges[0]] == frame.step.to_numpy()[edges[1]]))
            params = {"device": "cpu", "rounds": 3, "early_stopping": 2, "max_depth": 2, "learning_rate": .1,
                      "max_iter": 30, "trees": 3, "min_samples_leaf": 2, "epochs": 1, "hidden_dim": 8}
            models = ["elliptic_logistic", "elliptic_forest"]
            if importlib.util.find_spec("xgboost"):
                models += ["elliptic_xgboost", "elliptic_graph_xgboost"]
            if importlib.util.find_spec("catboost"):
                models.append("elliptic_catboost")
            if importlib.util.find_spec("lightgbm"):
                models.append("elliptic_lightgbm")
            if importlib.util.find_spec("torch_geometric"):
                models += ["elliptic_graphsage", "elliptic_gcn", "elliptic_gat"]
            for model in models:
                with self.subTest(model=model):
                    out = root / model
                    result = json.loads(train(out, params, model, root).read_text(encoding="utf-8"))
                    config = json.loads((out / "elliptic_config.json").read_text(encoding="utf-8"))
                    self.assertEqual(result["test_rows"], 28)
                    self.assertEqual(result["test_fraud_rows"], 7)
                    self.assertEqual(config["splits"]["test"]["unknown_rows"], 14)
                    self.assertFalse(result["threshold_was_optimized_on_test"])
                    self.assertIn("feature_93", config["features"])
                    self.assertNotIn("feature_94", config["features"])
                    with (out / "test_predictions.csv").open(encoding="utf-8", newline="") as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual(len(rows), 28)
                    self.assertTrue(all(row["amount"] == "" for row in rows))
                    actual = analyze(out / "test_predictions.csv", result["frozen_validation_threshold"], time_bucket=1)
                    self.assertEqual((actual["tp"], actual["fp"], actual["fn"]), (result["true_positives"], result["false_positives"], result["false_negatives"]))
                    self.assertEqual(actual["groups"]["amount"][0]["name"], "Tutar yok")
            for model in ("elliptic_logistic", "elliptic_graphsage"):
                if model == "elliptic_graphsage" and not importlib.util.find_spec("torch_geometric"):
                    continue
                out = root / (model + "_pre")
                result = json.loads(train(out, params, model, root, dataset="elliptic_pre").read_text(encoding="utf-8"))
                config = json.loads((out / "elliptic_config.json").read_text(encoding="utf-8"))
                self.assertEqual(result["test_rows"], 32)
                self.assertEqual(result["test_fraud_rows"], 8)
                self.assertEqual(config["dataset"], "elliptic_pre")
                self.assertEqual([(config["splits"][s]["first_step"], config["splits"][s]["last_step"]) for s in ("train", "validation", "test")], [(1, 28), (29, 34), (35, 42)])
                with (out / "test_predictions.csv").open(encoding="utf-8", newline="") as stream:
                    self.assertTrue(all(35 <= int(row["step"]) <= 42 for row in csv.DictReader(stream)))


if __name__ == "__main__":
    unittest.main()
