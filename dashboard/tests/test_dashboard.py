"""Regression tests for local API validation and isolated model training."""
import csv
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch, MagicMock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dashboard/ml"))
sys.path.insert(0, str(ROOT / "dashboard"))
import server
import dashboard_worker
import legacy.train_ieee_cis as train_ieee_cis
from analysis import analyze
from fixtures import make_legacy_artifacts


class DashboardTest(unittest.TestCase):
    def test_common_risk_algorithm_is_available_for_each_dataset(self):
        import rules.train_risk_algorithm as train_risk_algorithm
        for dataset in ("paysim", "ieee_cis", "elliptic", "elliptic_pre"):
            self.assertEqual(server.validate({"model": "risk_rules", "dataset": dataset}), ("risk_rules", {"device": "cpu"}))
        for threshold in (0.73, -0.1, 1.1, True, float('nan'), "0.5"):
            with self.assertRaises(ValueError):
                server.validate({"model": "risk_rules", "dataset": "paysim", "parameters": {"threshold": threshold}})
        with self.assertRaises(ValueError):
            server.validate({"model": "risk_rules", "dataset": "paysim", "parameters": {"device": "cuda"}})
        with tempfile.TemporaryDirectory() as temp, patch.object(train_risk_algorithm, "train") as train:
            dashboard_worker.execute(Path(temp), {"model": "risk_rules", "dataset": "elliptic_pre", "parameters": {"device": "cpu"}})
            train.assert_called_once_with(Path(temp) / "artifacts", "elliptic_pre", threshold=None)

    def test_elliptic_worker_forwards_split(self):
        import legacy.train_elliptic as train_elliptic
        with tempfile.TemporaryDirectory() as temp, patch.object(train_elliptic, "train") as train:
            dashboard_worker.execute(Path(temp), {"model": "elliptic_xgboost", "dataset": "elliptic_pre", "parameters": {}})
            train.assert_called_once_with(Path(temp) / "artifacts", {}, "elliptic_xgboost", dataset="elliptic_pre")

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("numpy", "pandas", "sklearn", "lightgbm")), "LightGBM dependencies not installed")
    def test_ieee_extended_model(self):
        import legacy.train_ieee_extended as train_ieee_extended
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with (root / "train_transaction.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "V1", "isFraud"])
                for i in range(300):
                    writer.writerow([i, i // 2, 10 + 40 * (i % 5 == 0), "W", i % 7, i % 4, int(i % 5 == 0)])
            with (root / "train_identity.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["TransactionID", "DeviceInfo", "id_01"])
                for i in reversed(range(0, 300, 2)):
                    writer.writerow([i, "unseen" if i >= 255 else "device", i % 3])
            model, params = server.validate({"dataset": "ieee_cis", "model": "ieee_lightgbm_extended", "parameters": {"rounds": 4, "early_stopping": 2, "max_depth": 2}})
            out = root / "out"
            metrics = json.loads(train_ieee_extended.train(out, params, root).read_text(encoding="utf-8"))
            config = json.loads((out / "ieee_config.json").read_text(encoding="utf-8"))
            self.assertTrue({"V1", "DeviceInfo", "id_01", "card_previous_count"}.issubset(config["features"]))
            self.assertNotIn("TransactionID", config["features"])
            self.assertNotIn("unseen", config["categorical_train_values"]["DeviceInfo"])
            self.assertLess(config["splits"]["train"]["last_time"], config["splits"]["validation"]["first_time"])
            actual = analyze(out / "test_predictions.csv", metrics["frozen_validation_threshold"])
            self.assertEqual((actual["tp"], actual["fp"], actual["fn"]), (metrics["true_positives"], metrics["false_positives"], metrics["false_negatives"]))
            self.assertTrue((out / server.ARTIFACTS[model][3]).exists())

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("numpy", "pandas", "sklearn", "catboost", "lightgbm")), "Boosting dependencies not installed")
    def test_paysim_additional_models(self):
        import legacy.train_paysim_models as train_paysim_models
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits = root / "output/data/paysim/splits"
            splits.mkdir(parents=True)
            fields = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud"]
            for split, start, count in (("train", 0, 160), ("validation", 160, 60), ("test", 220, 60)):
                with (splits / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(fields)
                    for i in range(start, start + count):
                        fraud = int(i % 5 == 0)
                        writer.writerow([i, "TRANSFER" if fraud else "PAYMENT", 10 + fraud * 40, 100, 50, 0, 50, fraud])
            for model in ("paysim_logistic", "paysim_forest", "paysim_catboost", "paysim_lightgbm"):
                _, params = server.validate({"dataset": "paysim", "model": model, "parameters": {"max_iter": 100, "trees": 4, "rounds": 4, "early_stopping": 2, "max_depth": 2}})
                run = root / model
                run.mkdir(parents=True)
                with patch.object(train_paysim_models, "ROOT", root):
                    metric_path = dashboard_worker.execute(run, {"model": model, "parameters": params})
                out = run / "artifacts"
                metrics = json.loads(metric_path.read_text(encoding="utf-8"))
                self.assertEqual(metrics["test_rows"], 60)
                self.assertFalse(metrics["threshold_was_optimized_on_test"])
                self.assertTrue((out / server.ARTIFACTS[model][3]).is_file())
                with __import__("numpy").load(out / "test_probabilities.npz") as predictions:
                    self.assertEqual(len(predictions["probabilities"]), 60)
                with patch.object(dashboard_worker, "ROOT", root):
                    dashboard_worker.save_predictions(run, model, metrics)
                actual = analyze(out / "test_predictions.csv", metrics["frozen_validation_threshold"])
                self.assertEqual((actual["tp"], actual["fp"], actual["fn"]), (metrics["true_positives"], metrics["false_positives"], metrics["false_negatives"]))
                self.assertEqual(server.validate({"dataset": "paysim", "model": model})[0], model)
                with self.assertRaises(ValueError):
                    server.validate({"dataset": "ieee_cis", "model": model})

    def test_multiple_jobs_can_start_independently(self):
        with tempfile.TemporaryDirectory() as temp:
            processes = [MagicMock(), MagicMock()]
            for process in processes:
                process.poll.return_value = None
            payload = {"model": "xgboost", "dataset": "paysim", "parameters": {}}
            with patch.object(server, "RUNS", Path(temp)), patch.object(server, "PROCESSES", {}), \
                 patch.object(server, "model_python", return_value=Path(sys.executable)), \
                 patch.object(server, "ensure_queue"), \
                 patch.object(server, "MAX_PARALLEL", 2), \
                 patch.object(server.subprocess, "Popen", side_effect=processes), \
                 patch.object(server.threading, "Thread"):
                first = server.start_job(payload)
                second = server.start_job(payload)
                server.queue_tick()
                self.assertNotEqual(first["id"], second["id"])
                self.assertIs(server.PROCESSES[first["id"]], processes[0])
                self.assertIs(server.PROCESSES[second["id"]], processes[1])
                self.assertTrue((Path(temp) / first["id"] / "run.json").exists())
                self.assertTrue((Path(temp) / second["id"] / "run.json").exists())

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("numpy", "pandas", "sklearn", "catboost", "lightgbm")), "IEEE boosting dependencies not installed")
    def test_ieee_boosting_models(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "train_transaction.csv"
            with source.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "isFraud"])
                for i in range(300):
                    writer.writerow([i, i // 2, 10 + (i % 5 == 0) * 50, "unseen" if i >= 255 else "W", i % 7, int(i % 5 == 0)])
            for model in ("ieee_catboost", "ieee_lightgbm"):
                _, params = server.validate({"dataset": "ieee_cis", "model": model, "parameters": {"rounds": 4, "early_stopping": 2, "max_depth": 2}})
                out = root / model
                metrics = json.loads(train_ieee_cis.train(out, params, source, model).read_text(encoding="utf-8"))
                config = json.loads((out / "ieee_config.json").read_text(encoding="utf-8"))
                self.assertLess(config["splits"]["train"]["last_time"], config["splits"]["validation"]["first_time"])
                self.assertNotIn("unseen", config["categorical_train_values"]["ProductCD"])
                actual = analyze(out / "test_predictions.csv", metrics["frozen_validation_threshold"])
                self.assertEqual((actual["tp"], actual["fp"], actual["fn"]), (metrics["true_positives"], metrics["false_positives"], metrics["false_negatives"]))
                self.assertTrue((out / server.ARTIFACTS[model][3]).is_file())

    def test_python_falls_back_from_incomplete_venv(self):
        incomplete = ROOT / ".venv-graphsage-runall" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        if not incomplete.is_file():
            self.skipTest("GraphSAGE virtual environment is not installed")
        base = Path(sys.base_prefix) / ("python.exe" if sys.platform == "win32" else "bin/python3")
        def check(arguments, **kwargs):
            return SimpleNamespace(returncode=1 if Path(arguments[0]) == incomplete else 0)
        with patch.object(sys, "executable", str(incomplete)), patch.object(server.subprocess, "run", side_effect=check):
            self.assertEqual(server.find_model_python(), base)

    def test_parameters_reject_untrusted_values(self):
        for model in ("elliptic_logistic", "elliptic_forest", "elliptic_xgboost", "elliptic_graph_xgboost", "elliptic_catboost", "elliptic_lightgbm", "elliptic_graphsage", "elliptic_gcn", "elliptic_gat"):
            self.assertEqual(server.validate({"model": model, "dataset": "elliptic"})[0], model)
            self.assertEqual(server.validate({"model": model, "dataset": "elliptic_pre"})[0], model)
            with self.assertRaises(ValueError):
                server.validate({"model": model, "dataset": "paysim"})
        with self.assertRaises(ValueError):
            server.validate({"model": "full", "dataset": "../../data"})
        with self.assertRaises(ValueError):
            server.validate({"model": "full", "dataset": "paysim", "parameters": {"max_depth": 1000}})
        with self.assertRaises(ValueError):
            server.validate({"model": "graphsage", "dataset": "paysim", "parameters": {"epochs": True}})
        model, params = server.validate({"model": "graphsage", "dataset": "paysim", "parameters": {"epochs": 2}})
        self.assertEqual((model, params["epochs"]), ("graphsage", 2))
        self.assertEqual(server.validate({"model":"graphsage","dataset":"ieee_cis"})[0],'graphsage')
        model, params = server.validate({"model": "ieee_xgboost", "dataset": "ieee_cis", "parameters": {"rounds": 3}})
        self.assertEqual((model, params["rounds"]), ("ieee_xgboost", 3))
        for model, parameters in (("ieee_logistic", {"max_iter": 25}), ("ieee_forest", {"trees": 4})):
            self.assertEqual(server.validate({"model": model, "dataset": "ieee_cis", "parameters": parameters})[0], model)
            with self.assertRaises(ValueError):
                server.validate({"model": model, "dataset": "paysim", "parameters": parameters})
            with self.assertRaises(ValueError):
                server.validate({"model": model, "dataset": "ieee_cis", "parameters": {"device": "cuda"}})

    def test_origin_and_token_required(self):
        http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{http.server_port}"
            session = json.load(urlopen(base + "/api/session"))
            self.assertTrue(session["models"])
            with patch("data_profiles.profile", return_value={"splits": [{"split": "test"}], "timeline": []}) as get_profile:
                result = json.load(urlopen(base + "/api/data?dataset=elliptic_pre"))
                self.assertEqual(result["splits"][0]["split"], "test")
                get_profile.assert_called_once_with(server.ROOT, "elliptic_pre")
            with tempfile.TemporaryDirectory() as empty, patch.object(server, "ROOT", Path(empty)):
                self.assertEqual(json.load(urlopen(base + "/api/data")), {"splits": [], "timeline": []})
            request = Request(base + "/api/runs", data=b"{}", headers={"Content-Type": "application/json", "Origin": "http://evil.test", "X-Dashboard-Token": session["token"]})
            with self.assertRaises(HTTPError) as context:
                urlopen(request)
            self.assertEqual(context.exception.code, 403)
            with patch.object(server, "start_job", return_value={"id": "test"}) as start:
                request = Request(base + "/api/runs", data=b"{}", headers={"Content-Type": "application/json", "Origin": base, "X-Dashboard-Token": session["token"]})
                self.assertEqual(json.load(urlopen(request))["id"], "test")
                start.assert_called_once()
            with tempfile.TemporaryDirectory() as temp, patch.object(server,'ROOT',Path(temp)):
                make_legacy_artifacts(Path(temp))
                detail = json.load(urlopen(base + "/api/detail?id=legacy-behavioral"))
                self.assertEqual(detail["run"]["model"], "behavioral_xgboost")
                self.assertEqual(detail['run']['dataset'],'paysim_no_balance')
                self.assertIsNotNone(detail["validation"])
                with self.assertRaises(HTTPError) as context:
                    urlopen(base + "/api/analysis?id=legacy-behavioral&threshold=0.5")
                self.assertEqual(context.exception.code, 404)
            with tempfile.TemporaryDirectory() as temp:
                runs = Path(temp)
                run = runs / "owned-job"
                run.mkdir(parents=True)
                (run / "run.json").write_text(json.dumps({"id": "owned-job", "status": "running"}), encoding="utf-8")
                process = MagicMock()
                process.poll.return_value = None
                with patch.object(server, "RUNS", runs), patch.object(server, "PROCESSES", {"owned-job": process}):
                    request = Request(base + "/api/cancel", data=b'{"id":"owned-job"}', headers={"Content-Type": "application/json", "Origin": base, "X-Dashboard-Token": session["token"]})
                    self.assertEqual(json.load(urlopen(request))["status"], "cancelled")
                    process.terminate.assert_called_once()
                (run / "run.json").write_text(json.dumps({"id": "owned-job", "status": "running", "pid": 12345}), encoding="utf-8")
                recovered = MagicMock()
                recovered.cmdline.return_value = [sys.executable, "-u", str(ROOT / "dashboard/ml/dashboard_worker.py"), str(run)]
                with patch.object(server, "RUNS", runs), patch.object(server, "PROCESSES", {}), \
                     patch.object(server, "find_record", return_value={"id": "owned-job", "status": "running", "pid": 12345}), \
                     patch("psutil.Process", return_value=recovered):
                    request = Request(base + "/api/cancel", data=b'{"id":"owned-job"}', headers={"Content-Type": "application/json", "Origin": base, "X-Dashboard-Token": session["token"]})
                    self.assertEqual(json.load(urlopen(request))["status"], "cancelled")
                    recovered.terminate.assert_called_once()
        finally:
            http.shutdown()
            http.server_close()
            thread.join()

    def test_worker_persists_result_and_error(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            initial = {"id": "demo", "model": "full", "parameters": {}}
            (run / "run.json").write_text(json.dumps(initial), encoding="utf-8")
            result = run / "metrics.json"
            result.write_text(json.dumps({"split": "test", "f1_score": 0.8, "precision": 0.9, "recall": 0.7}), encoding="utf-8")
            with patch.object(sys, "argv", ["worker", str(run)]), patch.object(dashboard_worker, "execute", return_value=result), patch.object(dashboard_worker, "save_predictions"):
                dashboard_worker.main()
            record = json.loads((run / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "completed")
            self.assertTrue(record["started_at"] and record["finished_at"])
            self.assertEqual(record["metrics"]["f1_score"], 0.8)
            (run / "run.json").write_text(json.dumps(initial), encoding="utf-8")
            with patch.object(sys, "argv", ["worker", str(run)]), patch.object(dashboard_worker, "execute", side_effect=RuntimeError("example")):
                with self.assertRaises(SystemExit):
                    dashboard_worker.main()
            record = json.loads((run / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "failed")
            self.assertIn("example", record["error"])

    def test_port_cannot_be_shared(self):
        http = server.DashboardServer(("127.0.0.1", 0), server.Handler)
        try:
            with self.assertRaises(OSError):
                server.DashboardServer(("127.0.0.1", http.server_port), server.Handler)
        finally:
            http.server_close()

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("numpy", "pandas", "xgboost", "sklearn")), "XGBoost dependencies not installed")
    def test_ieee_temporal_training_and_analysis(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "train_transaction.csv"
            with source.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "isFraud"])
                for i in reversed(range(120)):
                    writer.writerow([i, i // 2 * 60, 10 + 100 * (i % 5 == 0), "X" if i >= 102 else "W", 111, int(i % 5 == 0)])
            out = root / "results"
            params = {"rounds": 3, "early_stopping": 2, "max_depth": 2, "learning_rate": 0.1, "device": "cpu"}
            path = train_ieee_cis.train(out, params, source)
            metrics = json.loads(path.read_text(encoding="utf-8"))
            config = json.loads((out / "ieee_config.json").read_text(encoding="utf-8"))
            self.assertLess(config["splits"]["train"]["last_time"], config["splits"]["validation"]["first_time"])
            self.assertLess(config["splits"]["validation"]["last_time"], config["splits"]["test"]["first_time"])
            self.assertNotIn("X", config["categorical_train_values"]["ProductCD"])
            self.assertNotIn("TransactionID", config["features"])
            result = analyze(out / "test_predictions.csv", metrics["frozen_validation_threshold"], time_bucket=86400)
            self.assertEqual((result["tp"], result["fp"], result["fn"]), (metrics["true_positives"], metrics["false_positives"], metrics["false_negatives"]))
            self.assertEqual(sum(item["total"] for item in result["groups"]["time"]), metrics["test_rows"])
            run = root / "dashboard_run"
            run.mkdir(parents=True)
            with patch.object(train_ieee_cis, "DATA", root):
                dashboard_path = dashboard_worker.execute(run, {"model": "ieee_xgboost", "parameters": params})
            self.assertEqual(json.loads(dashboard_path.read_text(encoding="utf-8"))["test_rows"], metrics["test_rows"])
            self.assertTrue((run / "artifacts/test_predictions.csv").is_file())
            for model, parameters in (("ieee_logistic", {"device": "cpu", "max_iter": 100}),
                                      ("ieee_forest", {"device": "cpu", "trees": 4, "max_depth": 3, "min_samples_leaf": 2})):
                output = root / model
                output.mkdir(parents=True)
                with patch.object(train_ieee_cis, "DATA", root):
                    metric_path = dashboard_worker.execute(output, {"model": model, "parameters": parameters})
                model_metrics = json.loads(metric_path.read_text(encoding="utf-8"))
                model_config = json.loads((output / "artifacts/ieee_config.json").read_text(encoding="utf-8"))
                self.assertEqual(model_config["splits"], config["splits"])
                self.assertEqual(model_metrics["test_rows"], metrics["test_rows"])
                self.assertFalse(model_metrics["threshold_was_optimized_on_test"])
                self.assertTrue((output / "artifacts" / f"{model}_model.joblib").is_file())
                self.assertTrue((output / "artifacts/ieee_feature_importance.csv").is_file())
                recalculated = analyze(output / "artifacts/test_predictions.csv", model_metrics["frozen_validation_threshold"])
                self.assertEqual((recalculated["tp"], recalculated["fp"], recalculated["fn"]), (model_metrics["true_positives"], model_metrics["false_positives"], model_metrics["false_negatives"]))

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("numpy", "pandas", "xgboost", "sklearn")), "XGBoost dependencies not installed")
    def test_full_model_uses_isolated_result_and_validation_threshold(self):
        import legacy.train_xgboost_baseline as train
        import legacy.evaluate_xgboost_test as evaluate
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits = root / "output/data/paysim/splits"
            splits.mkdir(parents=True)
            fields = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud"]
            for name, start, count in (("train", 1, 36), ("validation", 37, 12), ("test", 49, 12)):
                with (splits / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(fields)
                    for step in range(start, start + count):
                        fraud = int(step % 3 == 0)
                        writer.writerow([step, "TRANSFER" if fraud else "PAYMENT", 100 + 900 * fraud, 1000, 100, 0, 900, fraud])
            (splits / "split_summary.csv").write_text("split,first_step,last_step\ntrain,1,36\nvalidation,37,48\ntest,49,60\n", encoding="utf-8")
            base = root / "output/legacy/baseline_models"
            base.mkdir(parents=True)
            make_legacy_artifacts(root, include_config=True)
            config = json.loads((base / "feature_configuration.json").read_text(encoding="utf-8"))
            config["xgboost_config_from_notebook"]["nthread"] = 1
            (base / "feature_configuration.json").write_text(json.dumps(config), encoding="utf-8")
            run = root / "run"
            run.mkdir(parents=True)
            record = {"model": "full", "parameters": {"rounds": 3, "early_stopping": 2, "max_depth": 2, "learning_rate": 0.1, "device": "cpu"}}
            with patch.object(dashboard_worker, "ROOT", root), patch.object(train, "TRAIN_FILE", splits / "train.csv"), \
                 patch.object(train, "VALIDATION_FILE", splits / "validation.csv"), patch.object(evaluate, "TEST_FILE", splits / "test.csv"), \
                 patch.object(evaluate, "SPLIT_SUMMARY_FILE", splits / "split_summary.csv"):
                metrics_path = dashboard_worker.execute(run, record)
                dashboard_worker.save_predictions(run, "full", json.loads(metrics_path.read_text(encoding="utf-8")))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            validation = json.loads((run / "artifacts/validation_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["test_rows"], 12)
            self.assertEqual(metrics["frozen_validation_threshold"], validation["decision_threshold"])
            self.assertEqual(metrics["true_positives"], 4)
            self.assertFalse(metrics["threshold_was_optimized_on_test"])
            self.assertTrue((run / "artifacts/xgboost_baseline.json").is_file())
            self.assertFalse((base / "xgboost_baseline.json").exists())
            analysis = analyze(run / "artifacts/test_predictions.csv", metrics["frozen_validation_threshold"])
            self.assertEqual((analysis["tp"], analysis["fp"], analysis["fn"]), (metrics["true_positives"], metrics["false_positives"], metrics["false_negatives"]))
            self.assertEqual(sum(row["total"] for row in analysis["groups"]["type"]), 12)
            self.assertEqual(analyze(run / "artifacts/test_predictions.csv", 1)["tp"], 0)
            with self.assertRaises(ValueError):
                analyze(run / "artifacts/test_predictions.csv", float('nan'))

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("numpy", "pandas", "xgboost", "sklearn")), "XGBoost dependencies not installed")
    def test_other_xgboost_adapters_use_isolated_outputs(self):
        import legacy.train_xgboost_no_balance_baseline as no_balance
        import legacy.train_behavioral_xgboost as behavioral
        import legacy.evaluate_behavioral_baseline as behavioral_eval
        import legacy.train_graph_baseline as graph
        import legacy.evaluate_graph_baseline as graph_eval
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits, features, edges, base = [root / name for name in ("output/data/paysim/splits", "output/data/paysim/behavioral", "output/data/paysim/graph", "output/legacy/baseline_models")]
            for directory in (splits, features, edges, base):
                directory.mkdir(parents=True)
            make_legacy_artifacts(root, include_config=True)
            config = json.loads((base / "feature_configuration.json").read_text(encoding="utf-8"))
            config["xgboost_config_from_notebook"]["nthread"] = 1
            (base / "feature_configuration.json").write_text(json.dumps(config), encoding="utf-8")
            categories = ["PAYMENT", "TRANSFER"]
            excluded = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFlaggedFraud", "nameOrig", "nameDest"]
            (features / "behavioral_feature_metadata.json").write_text(json.dumps({"base_features": ["step", "type", "amount"], "output/data/paysim/behavioral": ["behavior"], "model_numerical_features": ["step", "amount", "behavior"], "type_categories_fit_on_train": categories, "excluded_from_model": excluded}), encoding="utf-8")
            (edges / "graph_feature_metadata.json").write_text(json.dumps({"output/data/paysim/graph": ["graph_signal"], "type_categories_fit_on_train": categories, "excluded_from_model": excluded}), encoding="utf-8")
            for name, start, count in (("train", 1, 36), ("validation", 37, 12), ("test", 49, 12)):
                rows = [[step, "TRANSFER" if step % 3 == 0 else "PAYMENT", 100 + 900 * (step % 3 == 0), int(step % 3 == 0)] for step in range(start, start + count)]
                for path, extra in ((splits / f"{name}.csv", None), (features / f"{name}_behavioral.csv", "behavior"), (edges / f"{name}_graph.csv", "graph_signal")):
                    with path.open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["step", "type", "amount", *([extra] if extra else []), "isFraud"])
                        for step, category, amount, fraud in rows:
                            writer.writerow([step, category, amount, *([fraud] if extra else []), fraud])
            params = {"rounds": 3, "early_stopping": 2, "max_depth": 2, "learning_rate": 0.1, "device": "cpu"}
            overrides = [(no_balance, "TRAIN_FILE", splits / "train.csv"), (no_balance, "VALIDATION_FILE", splits / "validation.csv"), (no_balance, "TEST_FILE", splits / "test.csv"),
                         (no_balance, "FULL_TEST_METRICS_FILE", base / "xgboost_test_metrics.json"),
                         (behavioral_eval, "FULL_METRICS_FILE", base / "xgboost_test_metrics.json"),
                         (behavioral_eval, "NO_BALANCE_METRICS_FILE", root / "output/legacy/no_balance_models/xgboost_no_balance_metrics.json"),
                         (graph_eval, "FULL_DIRECTORY", base),
                         (graph_eval, "NO_BALANCE_DIRECTORY", root / "output/legacy/no_balance_models"),
                         (graph_eval, "BEHAVIORAL_MODEL_DIRECTORY", root / "output/legacy/behavioral_models"),
                         (behavioral, "FEATURE_DIRECTORY", features), (behavioral, "METADATA_FILE", features / "behavioral_feature_metadata.json"),
                         (behavioral_eval, "TEST_FILE", features / "test_behavioral.csv"),
                         (graph, "BEHAVIORAL_DIRECTORY", features), (graph, "GRAPH_DIRECTORY", edges),
                         (graph_eval, "BEHAVIORAL_DIRECTORY", features), (graph_eval, "GRAPH_DIRECTORY", edges)]
            with ExitStack() as stack:
                stack.enter_context(patch.object(dashboard_worker, "ROOT", root))
                for module, name, value in overrides:
                    stack.enter_context(patch.object(module, name, value))
                for model in ("no_balance", "behavioral", "graph"):
                    run = root / model
                    run.mkdir(parents=True)
                    path = dashboard_worker.execute(run, {"model": model, "parameters": params})
                    metrics = json.loads(path.read_text(encoding="utf-8"))
                    dashboard_worker.save_predictions(run, model, metrics)
                    self.assertEqual(metrics["test_rows"], 12)
                    actual = analyze(run / "artifacts/test_predictions.csv", metrics["frozen_validation_threshold"])
                    self.assertEqual((actual["tp"], actual["fp"], actual["fn"]), (metrics["true_positives"], metrics["false_positives"], metrics["false_negatives"]))
                    self.assertTrue(str(path).startswith(str(run)))


if __name__ == "__main__":
    unittest.main()
