"""Loopback-only dashboard API and training job launcher."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
from catalog import MODELS as CATALOG, DATASETS, model_list, dataset_list, normalize_record

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "output/runs"
TOKEN = secrets.token_urlsafe(32)
LOCK = threading.RLock()
PROCESSES = {}
MAX_PARALLEL = 1
_PYTHONS = {}
_QUEUE_STARTED = False
LEGACY_MODELS = {
    "full": ("Full baseline", "output/legacy/baseline_models/xgboost_test_metrics.json"),
    "no_balance": ("No-balance", "output/legacy/no_balance_models/xgboost_no_balance_metrics.json"),
    "behavioral": ("Behavioral", "output/legacy/behavioral_models/behavioral_metrics.json"),
    "graph": ("Behavioral + Graph", "output/legacy/graph_baseline_models/graph_metrics.json"),
    "graphsage": ("GraphSAGE", "output/legacy/graphsage_models/graphsage_test_metrics.json"),
    "paysim_logistic": ("PAYSim Lojistik Regresyon", None),
    "paysim_forest": ("PAYSim Random Forest", None),
    "paysim_catboost": ("PAYSim CatBoost", None),
    "paysim_lightgbm": ("PAYSim LightGBM", None),
    "ieee_xgboost": ("IEEE-CIS XGBoost", None),
    "ieee_logistic": ("IEEE-CIS Lojistik Regresyon", None),
    "ieee_forest": ("IEEE-CIS Random Forest", None),
    "ieee_behavioral": ("IEEE-CIS Behavioral", None),
    "ieee_graph": ("IEEE-CIS Behavioral + Graph", None),
    "ieee_graphsage": ("IEEE-CIS GraphSAGE", None),
    "ieee_catboost": ("IEEE-CIS CatBoost", None),
    "ieee_lightgbm": ("IEEE-CIS LightGBM", None),
    "ieee_lightgbm_extended": ("IEEE-CIS LightGBM Genişletilmiş", None),
    "elliptic_logistic": ("Elliptic Lojistik Regresyon", None),
    "elliptic_forest": ("Elliptic Random Forest", None),
    "elliptic_xgboost": ("Elliptic XGBoost", None),
    "elliptic_catboost": ("Elliptic CatBoost", None),
    "elliptic_lightgbm": ("Elliptic LightGBM", None),
    "elliptic_graph_xgboost": ("Elliptic Graph + XGBoost", None),
    "elliptic_graphsage": ("Elliptic GraphSAGE", None),
    "elliptic_gcn": ("Elliptic GCN", None),
    "elliptic_gat": ("Elliptic GAT", None),
    "risk_rules": ("Ortak Referans Risk Algoritması", None),
    "fixed_rules": ("Sabit Kurallı Fraud Modeli · Eğitimsiz", None),
}
SAGE_PYTHON = ROOT / ".venv-graphsage-runall" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
IEEE_PYTHON = ROOT / ".venv-ieee" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
ARTIFACTS = {
    "fixed_rules": ("", "fixed_validation_metrics.json", "fixed_training_history.json", "rules.fixed_rule_model.json", None),
    "risk_rules": ("", "risk_validation_metrics.json", "risk_training_history.json", "risk_model.json", None),
    "full": ("output/legacy/baseline_models", "validation_metrics.json", "training_history.json", "xgboost_baseline.json", None),
    "no_balance": ("output/legacy/no_balance_models", "xgboost_no_balance_validation_metrics.json", "xgboost_no_balance_training_history.json", "xgboost_no_balance_model.json", None),
    "behavioral": ("output/legacy/behavioral_models", "behavioral_validation_metrics.json", "behavioral_training_history.json", "behavioral_xgboost_model.json", "behavioral_feature_importance_gain.csv"),
    "graph": ("output/legacy/graph_baseline_models", "graph_validation_metrics.json", "graph_training_history.json", "graph_xgboost_model.json", "graph_feature_importance.csv"),
    "graphsage": ("output/legacy/graphsage_models", "graphsage_validation_metrics.json", "graphsage_training_history.json", "best_graphsage_model.pt", None),
    "paysim_logistic": ("output/data/paysim/splits", "paysim_validation_metrics.json", "paysim_training_history.json", "paysim_logistic_model.joblib", "paysim_feature_importance.csv"),
    "paysim_forest": ("output/data/paysim/splits", "paysim_validation_metrics.json", "paysim_training_history.json", "paysim_forest_model.joblib", "paysim_feature_importance.csv"),
    "paysim_catboost": ("output/data/paysim/splits", "paysim_validation_metrics.json", "paysim_training_history.json", "paysim_catboost_model.cbm", "paysim_feature_importance.csv"),
    "paysim_lightgbm": ("output/data/paysim/splits", "paysim_validation_metrics.json", "paysim_training_history.json", "paysim_lightgbm_model.txt", "paysim_feature_importance.csv"),
    "ieee_xgboost": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_xgboost_model.json", None),
    "ieee_logistic": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_logistic_model.joblib", "ieee_feature_importance.csv"),
    "ieee_forest": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_forest_model.joblib", "ieee_feature_importance.csv"),
    "ieee_behavioral": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_xgboost_model.json", None),
    "ieee_graph": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_xgboost_model.json", None),
    "ieee_graphsage": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_graphsage_model.pt", None),
    "ieee_catboost": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_catboost_model.cbm", "ieee_feature_importance.csv"),
    "ieee_lightgbm": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_lightgbm_model.txt", "ieee_feature_importance.csv"),
    "ieee_lightgbm_extended": ("datasets/ieee_cis", "ieee_validation_metrics.json", "ieee_training_history.json", "ieee_lightgbm_extended.txt", "ieee_feature_importance.csv"),
}
for _name, _file in (("logistic", "elliptic_model.joblib"), ("forest", "elliptic_model.joblib"),
                     ("xgboost", "elliptic_model.json"), ("graph_xgboost", "elliptic_model.json"),
                     ("catboost", "elliptic_model.cbm"), ("lightgbm", "elliptic_model.txt"),
                     ("graphsage", "elliptic_model.pt"), ("gcn", "elliptic_model.pt"), ("gat", "elliptic_model.pt")):
    ARTIFACTS["elliptic_" + _name] = ("datasets/eliptic", "elliptic_validation_metrics.json", "elliptic_training_history.json", _file,
                                       None if _name in ("graphsage", "gcn", "gat") else "elliptic_feature_importance.csv")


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


def records(include_ensembles=False):
    result = []
    if RUNS.exists():
        for path in RUNS.glob("*/run.json"):
            try:
                item = read_json(path)
                if item.get("model") in LEGACY_MODELS or item.get('model') in CATALOG or (include_ensembles and item.get('kind')=='ensemble'):
                    if item.get("status") == "running" and not alive(item.get("pid")):
                        item.update(status="interrupted", error="Eğitim süreci sonlandı; logu inceleyin.")
                    if item.get("status") == "queued" and not item.get('catalog_version') and item.get("id") not in PROCESSES:
                        created = datetime.fromisoformat(item["created_at"])
                        if (datetime.now(timezone.utc) - created).total_seconds() > 30:
                            item.update(status="interrupted", error="Eğitim süreci başlamadı; logu inceleyin.")
                    result.append(normalize_record(item))
            except (OSError, ValueError):
                continue
    for model, (name, source) in LEGACY_MODELS.items():
        if source is None:
            continue
        path = ROOT / source
        if path.is_file():
            try:
                result.append(normalize_record({"id": "legacy-" + model, "model": model, "model_name": name,
                               "dataset": "paysim", "status": "completed", "legacy": True,
                               "finished_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                               "metrics": read_json(path)}))
            except (OSError, ValueError):
                continue
    return sorted(result, key=lambda r: r.get("started_at") or r.get("finished_at") or "", reverse=True)


def integer(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{name}: {minimum}-{maximum} arasında tam sayı gerekli")
    return value


def validate(payload):
    if not isinstance(payload, dict) or payload.get("dataset") not in DATASETS:
        raise ValueError("Geçersiz veri kümesi.")
    model = payload.get("model")
    if model in CATALOG:
        return validate_common(payload)
    if model not in LEGACY_MODELS:
        raise ValueError("Geçersiz model")
    model_dataset = "ieee_cis" if model.startswith("ieee_") else "elliptic" if model.startswith("elliptic_") else "paysim"
    if model not in ("risk_rules", "fixed_rules") and payload["dataset"] != model_dataset and not (model_dataset == "elliptic" and payload["dataset"] == "elliptic_pre"):
        raise ValueError("Bu model seçili veri kümesini desteklemiyor.")
    p = payload.get("parameters", {})
    if not isinstance(p, dict):
        raise ValueError("Geçersiz parametreler")
    if model == "fixed_rules":
        if p.get("device", "cpu") != "cpu" or set(p) - {"device"}:
            raise ValueError("Sabit kurallar CPU kullanır; eğitim veya eşik optimizasyonu parametresi kabul etmez.")
        return model, {"device": "cpu"}
    if model == "risk_rules":
        if p.get("device", "cpu") != "cpu":
            raise ValueError("Referans risk algoritması CPU kullanır.")
        if p.get("threshold") is not None:
            raise ValueError("Risk eşiği doğrulama verisinde otomatik seçilir.")
        return model, {"device": "cpu"}
    if model in ("ieee_catboost", "ieee_lightgbm", "ieee_lightgbm_extended", "paysim_catboost", "paysim_lightgbm", "elliptic_catboost", "elliptic_lightgbm") and p.get("device", "cpu") != "cpu":
        raise ValueError("CatBoost ve LightGBM bu panelde CPU kullanır.")
    if model in ("ieee_catboost", "paysim_catboost", "elliptic_catboost"):
        integer(p.get("max_depth", 6), "max_depth", 1, 16)
    if model in ("ieee_logistic", "paysim_logistic", "elliptic_logistic"):
        if p.get("device", "cpu") != "cpu":
            raise ValueError("Lojistik regresyon sadece CPU kullanır.")
        return model, {"device": "cpu", "max_iter": integer(p.get("max_iter", 300), "max_iter", 1, 5000)}
    if model in ("ieee_forest", "paysim_forest", "elliptic_forest"):
        if p.get("device", "cpu") != "cpu":
            raise ValueError("Random Forest sadece CPU kullanır.")
        return model, {"device": "cpu", "trees": integer(p.get("trees", 100), "trees", 1, 500),
                       "max_depth": integer(p.get("max_depth", 12), "max_depth", 1, 30),
                       "min_samples_leaf": integer(p.get("min_samples_leaf", 5), "min_samples_leaf", 1, 1000)}
    elliptic_gnn = model in ("elliptic_graphsage", "elliptic_gcn", "elliptic_gat")
    sage = model in ("graphsage", "ieee_graphsage") or elliptic_gnn
    device = p.get("device", "auto" if sage else "cpu")
    if device not in ("auto", "cpu", "cuda") or (device == "auto" and not sage):
        raise ValueError("Geçersiz cihaz")
    if sage:
        if elliptic_gnn:
            return model, {"device": device, "epochs": integer(p.get("epochs", 10), "epochs", 1, 100),
                           "hidden_dim": integer(p.get("hidden_dim", 64), "hidden_dim", 8, 512)}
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
    return next((record for record in records(include_ensembles=True) if record["id"] == run_id), None)


def artifact_dir(record):
    if record.get("legacy"):
        return ROOT / ARTIFACTS[record.get('artifact_model',record['model'])][0]
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}-[a-f0-9]{8}", record["id"]):
        raise ValueError("Geçersiz çalışma kimliği")
    return RUNS / record["id"] / "artifacts"


def details(record):
    directory = artifact_dir(record)
    if record.get('catalog_version') == 2:
        config = read_json(directory/'config.json') if (directory/'config.json').is_file() else {}
        result = {'run':record,'configuration':config.get('parameters',{}),'features':config.get('features',[]),
                  'adapter':config.get('adapter',{}),'validation':read_json(directory/'validation_metrics.json') if (directory/'validation_metrics.json').is_file() else None,
                  'history':read_json(directory/'history.json') if (directory/'history.json').is_file() else None,
                  'importance':[],'importance_kind':config.get('importance_kind','none'),
                  'predictions_available':(directory/'test_predictions.csv').is_file()}
        if (directory/'feature_importance.csv').is_file():
            with (directory/'feature_importance.csv').open(encoding='utf-8',newline='') as stream:
                result['importance'] = sorted(list(csv.DictReader(stream)),key=lambda r:float(r['gain']),reverse=True)[:20]
        return result
    original_record = record
    record = dict(record, model=record.get('artifact_model',record['model']))
    _, validation_name, history_name, model_name, importance_name = ARTIFACTS[record["model"]]
    validation_path, history_path = directory / validation_name, directory / history_name
    config_name = "fixed_config.json" if record["model"] == "fixed_rules" else "risk_config.json" if record["model"] == "risk_rules" else "elliptic_config.json" if record["model"].startswith("elliptic_") else {"full": "feature_configuration.json", "no_balance": "xgboost_no_balance_feature_configuration.json",
                   "behavioral": "behavioral_feature_list.json", "graph": "graph_feature_list.json", "graphsage": "gnn.graphsage_config.json",
                   "ieee_xgboost": "ieee_config.json", "ieee_logistic": "ieee_config.json", "ieee_forest": "ieee_config.json",
                   "ieee_behavioral": "ieee_config.json", "ieee_graph": "ieee_config.json", "ieee_graphsage": "ieee_config.json",
                   "ieee_catboost": "ieee_config.json", "ieee_lightgbm": "ieee_config.json", "ieee_lightgbm_extended": "ieee_config.json",
                   "paysim_logistic": "paysim_config.json", "paysim_forest": "paysim_config.json", "paysim_catboost": "paysim_config.json", "paysim_lightgbm": "paysim_config.json"}[record["model"]]
    config_path = directory / config_name
    config = read_json(config_path) if config_path.is_file() else {}
    configuration = config.get("parameters", config.get("xgboost_parameters", config.get("xgboost_config_from_notebook", config.get("xgboost_config_inherited_from_full_baseline", config if record["model"] == "graphsage" else {}))))
    result = {"run": original_record, "validation": read_json(validation_path) if validation_path.is_file() else None,
              "history": read_json(history_path) if history_path.is_file() else None, "importance": [],
              "configuration": configuration, "importance_kind": config.get("importance_kind", "gain"), "predictions_available": (directory / "test_predictions.csv").is_file()}
    if importance_name and (directory / importance_name).is_file():
        with (directory / importance_name).open(encoding="utf-8", newline="") as stream:
            result["importance"] = sorted(list(csv.DictReader(stream)), key=lambda row: float(row["gain"]), reverse=True)[:20]
    elif record["model"] not in ("risk_rules", "fixed_rules", "graphsage", "ieee_graphsage", "elliptic_graphsage", "elliptic_gcn", "elliptic_gat") and (directory / model_name).is_file():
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
            elif 'rounds' in record.get('parameters',{}):
                rounds = re.findall(r"\[(\d+)\]\s+train-", content)
                if rounds:
                    result["progress"] = min(1, (int(rounds[-1]) + 1) / record["parameters"]["rounds"])
    return result


def find_model_python(packages="numpy, pandas, xgboost, sklearn"):
    """Use the server interpreter, or its base Python when a venv lacks ML packages."""
    base = Path(sys.base_prefix) / ("python.exe" if os.name == "nt" else "bin/python3")
    candidates = dict.fromkeys((Path(sys.executable), base))
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            check = subprocess.run(
                [str(candidate), "-c", "import " + packages],
                capture_output=True, timeout=30, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if check.returncode == 0:
                return candidate
        except (OSError, subprocess.SubprocessError):
            continue
    raise ValueError(f"Uygun Python bulunamadı: {packages} aynı ortamda kurulu olmalı.")


def validate_common(payload):
    model = payload['model']
    p = payload.get('parameters',{})
    if not isinstance(p,dict):
        raise ValueError('Geçersiz parametreler.')
    kind = CATALOG[model]['kind']
    allowed = {'device'} | ({'rounds','early_stopping','max_depth','learning_rate'} if kind=='boosting' else
              {'epochs','batch_size','hidden_dim'} if kind=='gnn' else {'max_iter'} if kind=='logistic' else
              {'trees','max_depth','min_samples_leaf'} if kind=='forest' else set())
    if set(p)-allowed:
        raise ValueError('Modelin desteklemediği parametreler: '+', '.join(sorted(set(p)-allowed)))
    device = p.get('device','auto' if kind=='gnn' else 'cpu')
    allowed_devices = ('auto','cpu','cuda') if kind=='gnn' else ('cpu','cuda') if model in ('xgboost','behavioral_xgboost','graph_xgboost') else ('cpu',)
    if device not in allowed_devices:
        raise ValueError('Bu model seçilen cihazı desteklemiyor.')
    params = {'device':device}
    defaults = ({'rounds':(1500,1,10000),'early_stopping':(100,1,1000),'max_depth':(6,1,16 if model=='catboost' else 20)} if kind=='boosting' else
                {'epochs':(10,1,100),'batch_size':(512,16,4096),'hidden_dim':(64,8,512)} if kind=='gnn' else
                {'max_iter':(300,1,5000)} if kind=='logistic' else
                {'trees':(100,1,500),'max_depth':(12,1,30),'min_samples_leaf':(5,1,1000)} if kind=='forest' else {})
    for name,(default,minimum,maximum) in defaults.items():
        params[name] = integer(p.get(name,default),name,minimum,maximum)
    if kind=='boosting':
        rate = p.get('learning_rate',.05)
        if isinstance(rate,bool) or not isinstance(rate,(float,int)) or not .001<=rate<=1:
            raise ValueError('learning_rate 0.001–1 arasında olmalı.')
        params['learning_rate'] = rate
    return model,params


def model_python(model):
    import time
    package = CATALOG[model]['package']
    required = 'numpy, pandas, sklearn' + (', torch, torch_geometric, pyg_lib' if package=='torch' else ', '+package if package!='sklearn' else '')
    cached = _PYTHONS.get(required)
    if cached and time.monotonic()-cached[0]<60:
        return cached[1]
    base = Path(sys.base_prefix)/('python.exe' if os.name=='nt' else 'bin/python3')
    candidates = dict.fromkeys([SAGE_PYTHON,Path(sys.executable),base,IEEE_PYTHON] if package=='torch' else
                              [IEEE_PYTHON,Path(sys.executable),base,SAGE_PYTHON] if package in ('catboost','lightgbm') else
                              [Path(sys.executable),base,IEEE_PYTHON,SAGE_PYTHON])
    for candidate in candidates:
        if candidate.is_file():
            try:
                checked = subprocess.run([str(candidate),'-c','import '+required],capture_output=True,timeout=30,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if checked.returncode==0:
                    _PYTHONS[required] = (time.monotonic(),candidate)
                    return candidate
            except (OSError,subprocess.SubprocessError):
                pass
    raise ValueError(f'{CATALOG[model]["name"]} ortamı bulunamadı. Gerekli paketler: {required}. README kurulumunu izleyin.')


def check_source(dataset,model):
    if not next(d for d in dataset_list(ROOT) if d['id']==dataset)['ready']:
        raise ValueError(DATASETS[dataset]['name']+' kaynak dosyaları eksik.')
    if dataset=='ieee_cis' and model=='lightgbm_extended' and not (ROOT/'datasets/ieee_cis/train_identity.csv').is_file():
        raise ValueError('IEEE-CIS Extended LightGBM için train_identity.csv gerekli.')


def start_job(payload):
    model,params = validate(payload)
    if model not in CATALOG:
        raise ValueError('Eski model kimliği yerine ortak katalogdan model seçin.')
    check_source(payload['dataset'],model)
    python = model_python(model)
    with LOCK:
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid4().hex[:8]
        directory = RUNS/run_id
        directory.mkdir(parents=True)
        record = dict(id=run_id,model=model,model_name=CATALOG[model]['name'],dataset=payload['dataset'],
                      parameters=params,status='queued',created_at=now(),catalog_version=2,
                      python=str(python),**({'batch_id':payload['batch_id']} if 'batch_id' in payload else {}))
        (directory/'run.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')
    ensure_queue()
    return record


def queue_tick():
    with LOCK:
        items = records(include_ensembles=True)
        active = {r['id'] for r in items if r['status']=='running' and alive(r.get('pid'))}
        active.update(key for key,process in PROCESSES.items() if process.poll() is None)
        queued = sorted((r for r in items if r['status']=='queued' and r.get('catalog_version')==2 and r['id'] not in active),key=lambda r:r['created_at'])
        ready = []
        lookup = {r['id']:r for r in items}
        for record in queued:
            dependencies = [lookup.get(rid) for rid in record.get('depends_on',[])]
            if any(d is None or d['status'] in ('failed','cancelled','interrupted') for d in dependencies):
                record.update(status='failed',finished_at=now(),error='Birleşimin bağlı olduğu model çalışması bulunamadı veya tamamlanamadı.')
                (RUNS/record['id']/'run.json').write_text(json.dumps(record,ensure_ascii=False),encoding='utf-8')
            elif all(d['status']=='completed' for d in dependencies):ready.append(record)
        for record in ready[:max(0,MAX_PARALLEL-len(active))]:
            directory = RUNS/record['id']
            log = (directory/'run.log').open('ab')
            try:
                process = subprocess.Popen([record['python'],'-u',str(ROOT/'dashboard/ml/dashboard_worker.py'),str(directory)],
                    cwd=ROOT,env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1'),
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                PROCESSES[record['id']] = process
                threading.Thread(target=monitor,args=(record['id'],process),daemon=True).start()
            except OSError as error:
                record.update(status='failed',finished_at=now(),error=str(error))
                (directory/'run.json').write_text(json.dumps(record,ensure_ascii=False),encoding='utf-8')
            finally:
                log.close()


def ensure_queue():
    global _QUEUE_STARTED,MAX_PARALLEL
    with LOCK:
        if _QUEUE_STARTED:
            return
        settings = ROOT/'output/queue_settings.json'
        if settings.is_file():
            try:
                MAX_PARALLEL = integer(read_json(settings).get('workers',1),'workers',1,4)
            except (ValueError,OSError):
                MAX_PARALLEL = 1
        _QUEUE_STARTED = True
        def loop():
            import time
            while True:
                try:
                    queue_tick()
                except Exception as error:
                    print('Queue: '+str(error),file=sys.stderr)
                time.sleep(1)
        threading.Thread(target=loop,daemon=True).start()


def start_batch(payload):
    global MAX_PARALLEL
    if not isinstance(payload,dict):
        raise ValueError('Geçersiz toplu çalışma isteği.')
    dataset,model = payload.get('dataset'),payload.get('model')
    scope = payload.get('scope')
    if dataset not in DATASETS or model not in CATALOG or scope not in ('single','model_all_datasets','dataset_all_models'):
        raise ValueError('Geçersiz toplu çalışma seçimi.')
    workers = integer(payload.get('workers',1),'workers',1,4)
    selected_params = payload.get('parameters',{})
    validate(dict(model=model,dataset=dataset,parameters=selected_params))
    with LOCK:
        MAX_PARALLEL = workers
        path = ROOT/'output/queue_settings.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({'workers':workers}),encoding='utf-8')
    pairs = [(dataset,model)] if scope=='single' else [(d,model) for d in DATASETS] if scope=='model_all_datasets' else [(dataset,m) for m in CATALOG]
    batch_id = uuid4().hex
    started,errors = [],[]
    # Report unavailable combinations individually; every accepted job is persistent.
    for d,m in pairs:
        p = {}
        if m==model:
            p = selected_params
        try:
            started.append(start_job(dict(dataset=d,model=m,parameters=p,batch_id=batch_id)))
        except ValueError as error:
            errors.append(dict(dataset=d,model=m,error=str(error)))
    return dict(batch_id=batch_id,runs=started,errors=errors,workers=workers)


def start_ensembles(payload):
    from ensemble_service import validate as validate_ensemble
    plans,errors = validate_ensemble(payload,records())
    python = model_python('logistic') if plans else None
    created = []
    with LOCK:
        for plan in plans:
            run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid4().hex[:8]
            directory = RUNS/run_id;directory.mkdir(parents=True)
            record = dict(id=run_id,kind='ensemble',model='ensemble',model_name='Hard / Soft Voting / Stacking',catalog_version=2,
                          status='queued',created_at=now(),python=str(python),**plan)
            (directory/'run.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8');created.append(record)
    if created:ensure_queue()
    return dict(runs=created,errors=errors)


def stop_children(pid):
    import psutil
    try:children = psutil.Process(pid).children(recursive=True)
    except psutil.NoSuchProcess:return
    for child in reversed(children):
        try:child.terminate()
        except psutil.NoSuchProcess:pass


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
            return self.response(200,dict(token=TOKEN,models=model_list(),datasets=dataset_list(ROOT),workers=MAX_PARALLEL))
        if path == "/api/runs":
            return self.response(200, {"runs": records()})
        if path=='/api/ensembles':
            return self.response(200,dict(runs=[r for r in records(include_ensembles=True) if r.get('kind')=='ensemble']))
        if path=='/api/ensemble-options':
            from ensemble_service import candidates
            return self.response(200,dict(datasets={d:candidates(records(),d) for d in DATASETS}))
        if path=='/api/ensemble-results':
            from ensemble_service import results
            query = parse_qs(urlsplit(self.path).query);record = find_record(query.get('id',[''])[0])
            if not record or record.get('kind')!='ensemble':return self.response(404,dict(error='Birleşim çalışması bulunamadı.'))
            try:return self.response(200,dict(run=record,**results(RUNS/record['id'],query)))
            except (OSError,ValueError) as error:return self.response(400,dict(error=str(error)))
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
                                                  time_bucket=86400 if record.get("dataset") == "ieee_cis" else 1 if record.get("dataset") in ("elliptic", "elliptic_pre") else 24))
            except (ValueError, OSError, KeyError) as error:
                return self.response(400, {"error": str(error)})
        if path == "/api/data":
            try:
                dataset = parse_qs(urlsplit(self.path).query).get("dataset", ["paysim"])[0]
                if dataset not in DATASETS:
                    raise ValueError("Geçersiz veri kümesi.")
                if dataset != "paysim" or "dataset" in parse_qs(urlsplit(self.path).query):
                    from data_profiles import profile
                    from dataset_docs import documentation
                    return self.response(200, dict(profile(ROOT, dataset),documentation=documentation(ROOT,dataset)))
                split_path = ROOT / "output/data/paysim/splits/split_summary.csv"
                timeline_path = ROOT / "output/data/reports/fraud_by_step.csv"
                splits, timeline = [], []
                if split_path.is_file():
                    with split_path.open(encoding="utf-8", newline="") as stream:
                        splits = list(csv.DictReader(stream))
                if timeline_path.is_file():
                    with timeline_path.open(encoding="utf-8", newline="") as stream:
                        timeline = list(csv.DictReader(stream))
                return self.response(200, {"splits": splits, "timeline": timeline})
            except (OSError, ValueError, KeyError) as error:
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
                  "/app.js": ("app.js", "text/javascript"), "/ensemble.js": ("ensemble.js", "text/javascript"), "/styles.css": ("styles.css", "text/css")}
        if path in assets:
            name, kind = assets[path]
            return self.response(200, (ROOT / "dashboard/web" / name).read_bytes(), kind + "; charset=utf-8")
        return self.response(404, {"error": "Not found"})

    def do_POST(self):
        origin = self.headers.get("Origin", "")
        expected = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
        if not self.valid_host() or origin not in expected or self.headers.get("X-Dashboard-Token") != TOKEN:
            return self.response(403, {"error": "Forbidden"})
        path = urlsplit(self.path).path
        if path not in ("/api/runs", "/api/batch", "/api/ensembles", "/api/cancel"):
            return self.response(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192 or self.headers.get_content_type() != "application/json":
                raise ValueError("Geçersiz istek")
            payload = json.loads(self.rfile.read(length))
            if path=='/api/batch':
                return self.response(202,start_batch(payload))
            if path=='/api/ensembles':
                return self.response(202,start_ensembles(payload))
            if path == "/api/cancel":
                run_id = payload.get("id") if isinstance(payload, dict) else None
                with LOCK:
                    process = PROCESSES.get(run_id)
                    queued_record = find_record(run_id)
                    if process is None and queued_record and queued_record['status']=='queued':
                        path = RUNS/run_id/'run.json'
                        record = read_json(path)
                        record.update(status='cancelled',finished_at=now(),error='Kullanıcı tarafından kuyruktan çıkarıldı.')
                        temporary = path.with_suffix('.cancel.tmp')
                        temporary.write_text(json.dumps(record,ensure_ascii=False),encoding='utf-8')
                        temporary.replace(path)
                        return self.response(200,record)
                    if process is None:
                        record = find_record(run_id)
                        if not record or record.get("status") != "running" or record.get("legacy"):
                            raise ValueError("Aktif çalışma bulunamadı.")
                        try:
                            import psutil
                            candidate = psutil.Process(record["pid"])
                            command = candidate.cmdline()
                            if len(command) < 4 or Path(command[-2]).resolve() != (ROOT / "dashboard/ml/dashboard_worker.py").resolve() or Path(command[-1]).resolve() != (RUNS / run_id).resolve():
                                raise ValueError("Çalışma süreci doğrulanamadı.")
                            if record.get('kind')=='ensemble':stop_children(candidate.pid)
                            candidate.terminate()
                        except Exception as error:
                            raise ValueError("Sunucu yeniden başlatıldıktan sonra süreç doğrulanamadı.") from error
                    else:
                        if process.poll() is not None:
                            raise ValueError("Aktif çalışma bulunamadı.")
                        if queued_record and queued_record.get('kind')=='ensemble':stop_children(process.pid)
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
    ensure_queue()
    server.serve_forever()
