"""Short notebook entry points; the isolated runtime performs all model work."""

import csv
import html
import json
import os
from pathlib import Path
import subprocess
import sys

from IPython.display import HTML, display

from graphsage_config import default_config

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "scripts/run_graphsage_notebook.py"
PYTHON = ROOT / ".venv-graphsage-runall" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MODELS = ROOT / "graphsage_models"


def run_command(command):
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise RuntimeError("GraphSAGE adımı başarısız oldu; yukarıdaki hata ayrıntısına bakın.")
    except KeyboardInterrupt:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
        else:
            process.terminate()
        process.wait()
        raise
    finally:
        process.stdout.close()


def setup_environment(build="auto"):
    run_command([sys.executable, "-u", str(RUNNER), "--build", build, "--setup-only"])


def run_stage(stage, config=None):
    command = [str(PYTHON), "-u", str(RUNNER), "--stage", stage]
    if config is not None:
        command.extend(["--config", json.dumps(config)])
    run_command(command)


def training_config():
    config = default_config()
    config.update(epochs=10, batch_size=512, neighbor_sizes=[10, 5])
    return config


def table(rows):
    body = "".join("<tr>" + "".join(f"<td style='padding:6px 10px;border-bottom:1px solid #8884'>{html.escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    display(HTML(f"<table style='border-collapse:collapse'>{body}</table>"))


def show_metadata():
    metadata = json.loads((ROOT / "graphsage_data/graphsage_data_metadata.json").read_text(encoding="utf-8"))
    rows = [["Graph", "Değer"], ["Hesap sayısı", f"{metadata['node_count']:,}"],
            ["Message edge", f"{metadata['message_edge_count']:,}"],
            ["Node / işlem özellik boyutu", f"{metadata['node_feature_dim']} / {metadata['transaction_feature_dim']}"]]
    rows += [[name, f"{value['rows']:,} işlem / {value['fraud_rows']:,} fraud"] for name, value in metadata["splits"].items()]
    table(rows)
    print("Zamansal kural:", metadata["temporal_rule"])


def chart(series, title, y_max=None):
    width, height, left, top, bottom = 720, 230, 50, 25, 40
    all_values = [value for _, values in series for value in values]
    maximum = y_max or max(all_values, default=1) or 1
    paths = []
    colors = ["#2b90d9", "#14b88a", "#e69d2e"]
    for index, (name, values) in enumerate(series):
        points = " ".join(f"{left + i * (width-left-20) / max(len(values)-1, 1):.1f},{top + (height-top-bottom) * (1-value/maximum):.1f}" for i, value in enumerate(values))
        paths.append(f"<polyline points='{points}' fill='none' stroke='{colors[index]}' stroke-width='2'/>")
        paths.append(f"<text x='{left + index*210}' y='{height-6}' fill='{colors[index]}' font-size='12'>{html.escape(name)}</text>")
    content = "".join(paths)
    display(HTML(f"<div><b>{html.escape(title)}</b><br><svg viewBox='0 0 {width} {height}' style='width:100%;max-width:{width}px;background:white' role='img' aria-label='{html.escape(title)}'><line x1='{left}' y1='{top}' x2='{left}' y2='{height-bottom}' stroke='#999'/><line x1='{left}' y1='{height-bottom}' x2='{width-20}' y2='{height-bottom}' stroke='#999'/><text x='2' y='{top+4}' fill='#555' font-size='11'>{maximum:.2f}</text><text x='26' y='{height-bottom+4}' fill='#555' font-size='11'>0</text>{content}</svg></div>"))


def show_history():
    history = json.loads((MODELS / "graphsage_training_history.json").read_text(encoding="utf-8"))
    keys = ["epoch", "train_loss", "validation_pr_auc", "validation_f1", "validation_threshold"]
    table([keys, *[[round(row[key], 5) for key in keys] for row in history]])
    chart([("Train loss", [row["train_loss"] for row in history])], "Epoch: train loss")
    chart([("Validation PR-AUC", [row["validation_pr_auc"] for row in history]),
           ("Validation F1", [row["validation_f1"] for row in history])], "Epoch: validation metrics", y_max=1)


def show_json(filename):
    values = json.loads((MODELS / filename).read_text(encoding="utf-8"))
    table([["Metrik", "Değer"], *[[key, round(value, 6) if isinstance(value, float) else value] for key, value in values.items()]])


def show_csv(filename):
    with (MODELS / filename).open(encoding="utf-8", newline="") as stream:
        table(list(csv.reader(stream)))


def show_diagnostics():
    result = subprocess.run([str(PYTHON), "-u", str(RUNNER), "--stage", "diagnostics"], cwd=ROOT,
                            capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    data = json.loads(result.stdout)
    print(f"Node embedding boyutu: {data['hidden_dim']}; işlem özellik boyutu: {data['transaction_feature_dim']}")
    table([["Sınıf", "Adet", "Ortalama", "Min", "Medyan", "Max"],
           *[[label, group["count"], *[round(group[key], 5) for key in ("mean", "min", "median", "max")]] for label, group in data["groups"].items()]])
    groups = data["groups"]
    chart([("Normal", [x / groups["0"]["count"] for x in groups["0"]["histogram"]]),
           ("Fraud", [x / groups["1"]["count"] for x in groups["1"]["histogram"]])],
          "Test olasılık dağılımı (0-1, sınıf başına normalize edilmiş)")
