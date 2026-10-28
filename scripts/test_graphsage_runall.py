"""Small end-to-end regression test without training on the full PAYSim data."""

import json
import gc
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import graphsage_utils as utils
import train_graphsage as training
import evaluate_graphsage as evaluation
import dashboard_worker
from graphsage_config import default_config
from run_graphsage_notebook import diagnostics, preflight, prepared_data_complete


class RunAllTest(unittest.TestCase):
    def test_notebook_cells_compile(self):
        notebook = json.loads((utils.PROJECT_ROOT / "gnn_test.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")

    def test_temporal_backend(self):
        preflight()

    def test_training_and_final_test(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "graphsage_data"
            directory.mkdir()
            # Non destination-sorted edges include same-step and future messages.
            np.save(directory / "edges.npy", np.array([[0, 2, 1, 3], [1, 1, 2, 1]], dtype=np.int64))
            np.save(directory / "time.npy", np.array([1, 4, 2, 9], dtype=np.float32))
            metadata = {"node_count": 4, "node_feature_dim": 1, "transaction_feature_dim": 7,
                        "message_edge_count": 4,
                        "message_graph": {"edge_index_file": "edges.npy", "edge_time_file": "time.npy"}, "splits": {}}
            for name in ("train", "validation", "test"):
                values = {"edge_label_index": np.array([[0, 2, 1, 0], [1, 1, 2, 3]], dtype=np.int64),
                          "edge_label": np.array([0, 1, 0, 1], dtype=np.uint8),
                          "edge_label_time": np.array([2.5, 2.5, 3.5, 5.5], dtype=np.float32),
                          "edge_attr": np.ones((4, 7), dtype=np.float32)}
                metadata["splits"][name] = {"rows": 4, "fraud_rows": 2}
                for key, value in values.items():
                    filename = f"{name}_{key}.npy"
                    np.save(directory / filename, value)
                    metadata["splits"][name][key + "_file"] = filename
            meta = directory / "graphsage_data_metadata.json"
            meta.write_text(json.dumps(metadata), encoding="utf-8")
            models = root / "models"
            config = default_config()
            config.update(hidden_dim=8, batch_size=2, neighbor_sizes=[2, 2], epochs=2, device="cpu")
            with patch.object(utils, "DATA_DIRECTORY", directory), patch.object(utils, "METADATA_FILE", meta), \
                 patch.object(training, "MODEL_DIRECTORY", models), patch.object(evaluation, "MODEL_DIRECTORY", models), \
                 patch.object(training, "GRAPHSAGE_CONFIG", config, create=True), \
                 patch("run_graphsage_notebook.ROOT", root):
                self.assertTrue(prepared_data_complete())
                training.main()
                evaluation.main()
                metrics = json.loads((models / "graphsage_test_metrics.json").read_text())
                self.assertEqual(metrics["test_rows"], 4)
                self.assertFalse(metrics["threshold_was_optimized_on_test"])
                self.assertEqual(sum(metrics[k] for k in ("true_positives", "false_positives", "true_negatives", "false_negatives")), 4)
                result = diagnostics(models)
                self.assertEqual(result["hidden_dim"], 8)
                self.assertEqual(result["groups"]["1"]["count"], 2)
                self.assertEqual(sum(result["groups"]["0"]["histogram"]), 2)
                dashboard_run = root / "dashboard_run"
                dashboard_run.mkdir()
                path = dashboard_worker.execute(dashboard_run, {"model": "graphsage", "parameters": {
                    "epochs": 1, "batch_size": 2, "hidden_dim": 8, "device": "cpu"}})
                self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["test_rows"], 4)
                self.assertEqual(path.parent, dashboard_run / "artifacts")
                (root / "time_splits").mkdir()
                with (root / "time_splits/test.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["step", "type", "amount", "isFraud"])
                    writer.writerows([[3, "PAYMENT", 1, 0], [3, "TRANSFER", 2, 1], [4, "PAYMENT", 3, 0], [6, "TRANSFER", 4, 1]])
                with patch.object(dashboard_worker, "ROOT", root):
                    dashboard_worker.save_predictions(dashboard_run, "graphsage", json.loads(path.read_text(encoding="utf-8")))
                self.assertTrue((dashboard_run / "artifacts/test_predictions.csv").is_file())
                (directory / "test_edge_attr.npy").unlink()
                self.assertFalse(prepared_data_complete())
            gc.collect()


if __name__ == "__main__":
    unittest.main()
