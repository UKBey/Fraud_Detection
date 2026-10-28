"""Loopback-only dashboard API and training job launcher."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import math
import os
from pathlib import Path
import secrets
import re
import socket
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
from analysis import analyze

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "dashboard_runs"
TOKEN = secrets.token_urlsafe(32)
LOCK = threading.Lock()
PROCESSES = {}
MODELS = {
    "full": ("Full baseline", "baseline_models/xgboost_test_metrics.json"),
    "no_balance": ("No-balance", "no_balance_models/xgboost_no_balance_metrics.json"),
    "behavioral": ("Behavioral", "behavioral_models/behavioral_metrics.json"),
    "graph": ("Behavioral + Graph", "graph_baseline_models/graph_metrics.json"),
    "graphsage": ("GraphSAGE", "graphsage_models/graphsage_test_metrics.json"),
    "ieee_xgboost": ("IEEE-CIS XGBoost", None),
    "ieee_logistic": ("IEEE-CIS Lojistik Regresyon", None),
    "ieee_forest": ("IEEE-CIS Random Forest", None),
}
SAGE_PYTHON = ROOT / ".venv-graphsage-runall" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
ARTIFACTS = {
    "full": ("baseline_models", "validation_metrics.json", "training_history.json", "xgboost_baseline.json", None),
    "no_balance": ("no_balance_models", "xgboost_no_balance_validation_metrics.json", "xgboost_no_balance_training_history.json", "xgboost_no_balance_model.json", None),
    "behavioral": ("behavioral_models", "behavioral_validation_metrics.json", "behavioral_training_history.json", "behavioral_xgboost_model.json", "behavioral_feature_importance_gain.csv"),
    "graph": ("graph_baseline_models", "graph_validation_metrics.json", "graph_training_history.json", "graph_xgboost_model.json", "graph_feature_importance.csv"),
    "graphsage": ("graphsage_models", "graphsage_validation_metrics.json", "graphsage_training_history.json", "best_graphsage_model.pt", None),
    "ieee_xgboost": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_xgboost_model.json", None),
    "ieee_logistic": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_logistic_model.joblib", "ieee_feature_importance.csv"),
    "ieee_forest": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_forest_model.joblib", "ieee_feature_importance.csv"),
}


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        try:
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def records():
    result = []
    if RUNS.exists():
        for path in RUNS.glob("*/run.json"):
            try:
                item = read_json(path)
                if item.get("model") in MODELS:
                    if item.get("status") == "running" and not alive(item.get("pid")):
                        item.update(status="interrupted", error="Eğitim süreci sonlandı; logu inceleyin.")
                    if item.get("status") == "queued" and item.get("id") not in PROCESSES:
                        created = datetime.fromisoformat(item["created_at"])
                        if (datetime.now(timezone.utc) - created).total_seconds() > 30:
                            item.update(status="interrupted", error="Eğitim süreci başlamadı; logu inceleyin.")
                    result.append(item)
            except (OSError, ValueError):
                continue
    for model, (name, source) in MODELS.items():
        if source is None:
            continue
        path = ROOT / source
        if path.is_file():
            try:
                result.append({"id": "legacy-" + model, "model": model, "model_name": name,
                               "dataset": "paysim", "status": "completed", "legacy": True,
                               "finished_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                               "metrics": read_json(path)})
            except (OSError, ValueError):
                continue
    return sorted(result, key=lambda r: r.get("started_at") or r.get("finished_at") or "", reverse=True)


def integer(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{name}: {minimum}-{maximum} arasında tam sayı gerekli")
    return value


def validate(payload):
    if not isinstance(payload, dict) or payload.get("dataset") not in ("paysim", "ieee_cis"):
        raise ValueError("Geçersiz veri kümesi.")
    model = payload.get("model")
    if model not in MODELS:
        raise ValueError("Geçersiz model")
    if (payload["dataset"] == "ieee_cis") != model.startswith("ieee_"):
        raise ValueError("Bu model seçili veri kümesini desteklemiyor.")
    p = payload.get("parameters", {})
    if not isinstance(p, dict):
        raise ValueError("Geçersiz parametreler")
    if model == "ieee_logistic":
        if p.get("device", "cpu") != "cpu":
            raise ValueError("Lojistik regresyon sadece CPU kullanır.")
        return model, {"device": "cpu", "max_iter": integer(p.get("max_iter", 300), "max_iter", 1, 5000)}
    if model == "ieee_forest":
        if p.get("device", "cpu") != "cpu":
            raise ValueError("Random Forest sadece CPU kullanır.")
        return model, {"device": "cpu", "trees": integer(p.get("trees", 100), "trees", 1, 500),
                       "max_depth": integer(p.get("max_depth", 12), "max_depth", 1, 30),
                       "min_samples_leaf": integer(p.get("min_samples_leaf", 5), "min_samples_leaf", 1, 1000)}
    device = p.get("device", "auto" if model == "graphsage" else "cpu")
    if device not in ("auto", "cpu", "cuda") or (device == "auto" and model != "graphsage"):
        raise ValueError("Geçersiz cihaz")
    if model == "graphsage":
        return model, {"device": device, "epochs": integer(p.get("epochs", 10), "epochs", 1, 100),
                       "batch_size": integer(p.get("batch_size", 512), "batch_size", 16, 4096),
                       "hidden_dim": integer(p.get("hidden_dim", 64), "hidden_dim", 8, 512)}
    learning_rate = p.get("learning_rate", 0.05)
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not 0.001 <= learning_rate <= 1:
        raise ValueError("learning_rate: 0.001-1 arasında sayı gerekli")
    return model, {"device": device, "rounds": integer(p.get("rounds", 1500), "rounds", 1, 10000),
                   "early_stopping": integer(p.get("early_stopping", 100), "early_stopping", 1, 1000),
                   "max_depth": integer(p.get("max_depth", 6), "max_depth", 1, 20), "learning_rate": learning_rate}


def find_record(run_id):
    return next((record for record in records() if record["id"] == run_id), None)


def artifact_dir(record):
    if record.get("legacy"):
        return ROOT / ARTIFACTS[record["model"]][0]
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}-[a-f0-9]{8}", record["id"]):
        raise ValueError("Geçersiz çalışma kimliği")
    return RUNS / record["id"] / "artifacts"


def details(record):
    directory = artifact_dir(record)
    _, validation_name, history_name, model_name, importance_name = ARTIFACTS[record["model"]]
    validation_path, history_path = directory / validation_name, directory / history_name
    config_name = {"full": "feature_configuration.json", "no_balance": "xgboost_no_balance_feature_configuration.json",
                   "behavioral": "behavioral_feature_list.json", "graph": "graph_feature_list.json", "graphsage": "graphsage_config.json",
                   "ieee_xgboost": "ieee_config.json", "ieee_logistic": "ieee_config.json", "ieee_forest": "ieee_config.json"}[record["model"]]
    config_path = directory / config_name
    config = read_json(config_path) if config_path.is_file() else {}
    configuration = config.get("parameters", config.get("xgboost_parameters", config.get("xgboost_config_from_notebook", config.get("xgboost_config_inherited_from_full_baseline", config if record["model"] == "graphsage" else {}))))
    result = {"run": record, "validation": read_json(validation_path) if validation_path.is_file() else None,
              "history": read_json(history_path) if history_path.is_file() else None, "importance": [],
              "configuration": configuration, "importance_kind": config.get("importance_kind", "gain"), "predictions_available": (directory / "test_predictions.csv").is_file()}
    if importance_name and (directory / importance_name).is_file():
        with (directory / importance_name).open(encoding="utf-8", newline="") as stream:
            result["importance"] = sorted(list(csv.DictReader(stream)), key=lambda row: float(row["gain"]), reverse=True)[:20]
    elif record["model"] != "graphsage" and (directory / model_name).is_file():
        try:
            import xgboost as xgb
            model = xgb.Booster()
            model.load_model(directory / model_name)
            result["importance"] = [{"feature": name, "gain": value} for name, value in sorted(model.get_score(importance_type="gain").items(), key=lambda item: item[1], reverse=True)[:20]]
        except Exception as error:
            result["importance_error"] = str(error)
    return result


def job_system(record):
    result = {"elapsed_seconds": None, "cpu_percent": None, "memory_bytes": None,
              "gpu_memory_used_mb": None, "gpu_memory_total_mb": None, "progress": None}
    if record.get("started_at"):
        end = datetime.fromisoformat(record["finished_at"]) if record.get("finished_at") else datetime.now(timezone.utc)
        result["elapsed_seconds"] = max(0, (end - datetime.fromisoformat(record["started_at"])).total_seconds())
    if record.get("status") == "running":
        try:
            import psutil
            process = psutil.Process(record["pid"])
            result["memory_bytes"] = process.memory_info().rss
            result["cpu_seconds"] = sum(process.cpu_times()[:2])
        except Exception:
            pass
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            used, total = gpu.stdout.splitlines()[0].split(",")
            result["gpu_memory_used_mb"], result["gpu_memory_total_mb"] = int(used), int(total)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
        log = RUNS / record["id"] / "run.log"
        if log.is_file():
            with log.open("rb") as stream:
                stream.seek(0, 2); stream.seek(max(0, stream.tell() - 30000))
                content = stream.read().decode("utf-8", errors="replace")
            matches = re.findall(r"Epoch\s+(\d+):\s+([\d,]+)/([\d,]+)", content)
            if matches:
                epoch, done, total = matches[-1]
                value = (int(epoch) - 1 + int(done.replace(',', '')) / int(total.replace(',', ''))) / record["parameters"]["epochs"]
                result["progress"] = min(1, value)
            elif record["model"] != "graphsage":
                rounds = re.findall(r"\[(\d+)\]\s+train-", content)
                if rounds:
                    result["progress"] = min(1, (int(rounds[-1]) + 1) / record["parameters"]["rounds"])
    return result


def start_job(payload):
    model, params = validate(payload)
    dataset = payload["dataset"]
    if dataset == "ieee_cis" and not (ROOT / "datasets/ieee_cis/train_transaction.csv").is_file():
        raise ValueError("IEEE-CIS verisi indirilmedi: datasets/ieee_cis/train_transaction.csv. README dosyasındaki Kaggle adımlarını izleyin.")
    python = SAGE_PYTHON if model == "graphsage" else Path(sys.executable)
    if model == "graphsage" and not python.is_file():
        raise ValueError("GraphSAGE ortamı yok; önce gnn_test.ipynb ortam kontrolü adımını çalıştırın.")
    if model != "graphsage" and any(importlib.util.find_spec(name) is None for name in ("numpy", "pandas", "xgboost", "sklearn")):
        raise ValueError("Sunucunun Python ortamında numpy, pandas, xgboost ve scikit-learn gerekli.")
    with LOCK:
        if any(process.poll() is None for process in PROCESSES.values()) or any(
            item.get("status") == "running" and alive(item.get("pid")) for item in records() if not item.get("legacy")
        ):
            raise ValueError("Bir eğitim zaten çalışıyor. Tamamlanmasını bekleyin.")
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
        run_dir = RUNS / run_id
        run_dir.mkdir(parents=True)
        record = {"id": run_id, "model": model, "model_name": MODELS[model][0], "dataset": dataset,
                  "parameters": params, "status": "queued", "created_at": now()}
        (run_dir / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        log = (run_dir / "run.log").open("ab")
        try:
            environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            process = subprocess.Popen([str(python), "-u", str(ROOT / "scripts/dashboard_worker.py"), str(run_dir)],
                                       cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as error:
            record.update(status="failed", error=str(error), finished_at=now())
            (run_dir / "run.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            raise ValueError(f"Eğitim başlatılamadı: {error}") from error
        finally:
            log.close()
        PROCESSES[run_id] = process
        threading.Thread(target=monitor, args=(run_id, process), daemon=True).start()
        return record


def monitor(run_id, process):
    code = process.wait()
    path = RUNS / run_id / "run.json"
    with LOCK:
        try:
            item = read_json(path)
            if item["status"] in ("queued", "running"):
                item.update(status="failed", finished_at=now(), error=f"Worker durdu (exit code {code}); logu inceleyin.")
                path.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")
        finally:
            PROCESSES.pop(run_id, None)


class Handler(BaseHTTPRequestHandler):
    def response(self, status, data, content_type="application/json; charset=utf-8"):
        content = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def valid_host(self):
        return self.headers.get("Host", "").lower() in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

    def do_GET(self):
        if not self.valid_host():
            return self.response(403, {"error": "Invalid host"})
        path = urlsplit(self.path).path
        if path == "/api/session":
            return self.response(200, {"token": TOKEN, "models": [{"id": k, "name": v[0], "dataset": "ieee_cis" if k.startswith("ieee_") else "paysim"} for k, v in MODELS.items()],
                                       "datasets": [{"id": "paysim", "name": "PAYSim - temporal split", "ready": True},
                                                    {"id": "ieee_cis", "name": "IEEE-CIS - temporal holdout", "ready": (ROOT / "datasets/ieee_cis/train_transaction.csv").is_file()}]})
        if path == "/api/runs":
            return self.response(200, {"runs": records()})
        if path in ("/api/detail", "/api/analysis", "/api/system"):
            query = parse_qs(urlsplit(self.path).query)
            record = find_record(query.get("id", [""])[0])
            if record is None:
                return self.response(404, {"error": "Çalışma bulunamadı."})
            try:
                if path == "/api/detail":
                    return self.response(200, details(record))
                if path == "/api/system":
                    return self.response(200, job_system(record))
                predictions = artifact_dir(record) / "test_predictions.csv"
                if not predictions.is_file():
                    return self.response(404, {"error": "Bu çalışmanın işlem bazlı test tahminleri yok. Yeni bir eğitim çalıştırın."})
                filters = {key: query[key][0] for key in ("type", "error") if key in query}
                if filters.get("error", "all") not in ("all", "fp", "fn"):
                    raise ValueError("Geçersiz hata türü")
                for key in ("min_amount", "max_amount", "min_step", "max_step"):
                    if key in query:
                        value = float(query[key][0])
                        if not math.isfinite(value) or value < 0:
                            raise ValueError("Filtreler negatif olmayan sayılar olmalı")
                        filters[key] = value
                if filters.get("min_amount", 0) > filters.get("max_amount", float('inf')) or filters.get("min_step", 0) > filters.get("max_step", float('inf')):
                    raise ValueError("Alt sınır üst sınırı aşamaz")
                return self.response(200, analyze(predictions, float(query.get("threshold", ["0.5"])[0]), filters,
                                                  time_bucket=86400 if record.get("dataset") == "ieee_cis" else 24))
            except (ValueError, OSError, KeyError) as error:
                return self.response(400, {"error": str(error)})
        if path == "/api/data":
            try:
                split_path = ROOT / "time_splits/split_summary.csv"
                timeline_path = ROOT / "dataset_reports/fraud_by_step.csv"
                splits, timeline = [], []
                if split_path.is_file():
                    with split_path.open(encoding="utf-8", newline="") as stream:
                        splits = list(csv.DictReader(stream))
                if timeline_path.is_file():
                    with timeline_path.open(encoding="utf-8", newline="") as stream:
                        timeline = list(csv.DictReader(stream))
                return self.response(200, {"splits": splits, "timeline": timeline})
            except OSError as error:
                return self.response(500, {"error": str(error)})
        if path == "/api/log":
            run_id = parse_qs(urlsplit(self.path).query).get("id", [""])[0]
            if not all(c.isalnum() or c == "-" for c in run_id) or not run_id:
                return self.response(400, {"error": "Invalid id"})
            log = RUNS / run_id / "run.log"
            if not log.is_file():
                return self.response(404, {"error": "Log bulunamadı"})
            with log.open("rb") as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - 30000))
                return self.response(200, {"log": stream.read().decode("utf-8", errors="replace")})
        assets = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
                  "/app.js": ("app.js", "text/javascript"), "/styles.css": ("styles.css", "text/css"),
                  "/controls.css": ("controls.css", "text/css")}
        if path in assets:
            name, kind = assets[path]
            return self.response(200, (ROOT / "dashboard" / name).read_bytes(), kind + "; charset=utf-8")
        return self.response(404, {"error": "Not found"})

    def do_POST(self):
        origin = self.headers.get("Origin", "")
        expected = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
        if not self.valid_host() or origin not in expected or self.headers.get("X-Dashboard-Token") != TOKEN:
            return self.response(403, {"error": "Forbidden"})
        path = urlsplit(self.path).path
        if path not in ("/api/runs", "/api/cancel"):
            return self.response(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192 or self.headers.get_content_type() != "application/json":
                raise ValueError("Geçersiz istek")
            payload = json.loads(self.rfile.read(length))
            if path == "/api/cancel":
                run_id = payload.get("id") if isinstance(payload, dict) else None
                with LOCK:
                    process = PROCESSES.get(run_id)
                    if process is None:
                        record = find_record(run_id)
                        if not record or record.get("status") != "running" or record.get("legacy"):
                            raise ValueError("Aktif çalışma bulunamadı.")
                        try:
                            import psutil
                            candidate = psutil.Process(record["pid"])
                            command = candidate.cmdline()
                            if len(command) < 4 or Path(command[-2]).resolve() != (ROOT / "scripts/dashboard_worker.py").resolve() or Path(command[-1]).resolve() != (RUNS / run_id).resolve():
                                raise ValueError("Çalışma süreci doğrulanamadı.")
                            candidate.terminate()
                        except Exception as error:
                            raise ValueError("Sunucu yeniden başlatıldıktan sonra süreç doğrulanamadı.") from error
                    else:
                        if process.poll() is not None:
                            raise ValueError("Aktif çalışma bulunamadı.")
                        process.terminate()
                    run_path = RUNS / run_id / "run.json"
                    record = read_json(run_path)
                    record.update(status="cancelled", finished_at=now(), error="Kullanıcı tarafından durduruldu.")
                    temporary = run_path.with_suffix(".cancel.tmp")
                    temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
                    temporary.replace(run_path)
                return self.response(200, record)
            record = start_job(payload)
            return self.response(202, record)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            return self.response(400, {"error": str(error)})


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = DashboardServer(("127.0.0.1", args.port), Handler)
    print(f"Dashboard: http://127.0.0.1:{server.server_port}/", flush=True)
    server.serve_forever()
