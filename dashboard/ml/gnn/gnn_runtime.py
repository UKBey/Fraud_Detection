"""Install and validate the isolated dashboard GNN environment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'dashboard/ml'))
ENV = ROOT / ".venv-graphsage-runall"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(arguments):
    print("Running:", " ".join(map(str, arguments)), flush=True)
    subprocess.run(list(map(str, arguments)), cwd=ROOT, check=True)


def setup(build):
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        raise RuntimeError("Run the environment setup with Python 3.10-3.13 (3.11 recommended).")
    if build == "auto":
        build = "cu128" if shutil.which("nvidia-smi") else "cpu"
    if not PYTHON.exists():
        print("Creating isolated environment:", ENV, flush=True)
        venv.EnvBuilder(with_pip=True).create(ENV)
    marker = ENV / "graphsage-runtime.json"
    expected = {"torch": "2.8.0", "pyg": "2.6.1", "pyg_lib": "0.6.0", "build": build}
    if not marker.exists() or json.loads(marker.read_text()) != expected:
        run([PYTHON, "-m", "pip", "install", "--upgrade", "pip"])
        run([PYTHON, "-m", "pip", "install", f"torch==2.8.0+{build}",
             "--index-url", f"https://download.pytorch.org/whl/{build}"])
        run([PYTHON, "-m", "pip", "install", "--only-binary=:all:", "--no-index",
             f"pyg_lib==0.6.0+pt28{build}", "-f", f"https://data.pyg.org/whl/torch-2.8.0+{build}.html"])
        run([PYTHON, "-m", "pip", "install", "torch-geometric==2.6.1",
             "numpy==1.26.4", "pandas==2.2.3", "scikit-learn==1.6.1"])
        marker.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return build


def preflight():
    """Exercise the actual sampler, classifier, backward pass and checkpoint format."""
    import tempfile
    import numpy as np
    import torch
    import torch_geometric
    from torch_geometric.data import Data
    from torch_geometric.loader import LinkNeighborLoader
    from gnn.graphsage_config import default_config
    from gnn.graphsage_model import build_graphsage_model
    from gnn.graphsage_utils import make_temporal_link_loader, batch_edge_attributes

    config = default_config()
    config.update(hidden_dim=8, batch_size=2, neighbor_sizes=[2, 2])
    # Deliberately unsorted destinations and future edges expose sorting/time regressions.
    data = Data(x=torch.ones(4, 1), edge_index=torch.tensor([[0, 2, 1, 3], [1, 1, 2, 1]]),
                edge_time=torch.tensor([1, 4, 2, 9]))
    split = {"edge_label_index": torch.tensor([[0, 2], [1, 1]]),
             "edge_label": torch.tensor([0, 1]), "edge_label_time": torch.tensor([2, 2]),
             "edge_attr": np.ones((2, 7), dtype=np.float32)}
    loader = make_temporal_link_loader(data, split, config, LinkNeighborLoader, False)
    batch = next(iter(loader))
    assert torch.all(batch.edge_time <= 2), "Future edges leaked into temporal sampling"
    assert batch.edge_label.numel() == 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_graphsage_model(1, 7, config).to(device)
    attributes = batch_edge_attributes(split, batch.input_id, device, torch)
    logits = model(batch.to(device), attributes)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch.edge_label.float())
    assert torch.isfinite(loss)
    loss.backward()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "model.pt"
        torch.save({"model_state_dict": model.state_dict(), "config": config}, path)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model_state_dict"])
    print(f"Preflight OK | torch={torch.__version__} | PyG={torch_geometric.__version__} | device={device}", flush=True)


def prepared_data_complete():
    import numpy as np
    directory = ROOT / "output/data/paysim/graphsage"
    metadata_file = directory / "graphsage_data_metadata.json"
    if not metadata_file.exists():
        return False
    try:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        assert np.load(directory / metadata["message_graph"]["edge_index_file"], mmap_mode="r").shape == (2, metadata["message_edge_count"])
        assert np.load(directory / metadata["message_graph"]["edge_time_file"], mmap_mode="r").shape == (metadata["message_edge_count"],)
        for split in metadata["splits"].values():
            for key in ("edge_label_index_file", "edge_label_file", "edge_label_time_file", "edge_attr_file"):
                array = np.load(directory / split[key], mmap_mode="r")
                assert array.shape[1 if key == "edge_label_index_file" else 0] == split["rows"]
        return True
    except (OSError, ValueError, KeyError, AssertionError):
        return False


def diagnostics(model_directory):
    import numpy as np
    import torch
    checkpoint = torch.load(model_directory / "best_graphsage_model.pt", map_location="cpu", weights_only=True)
    with np.load(model_directory / "graphsage_test_probabilities.npz") as scores:
        groups = {}
        for label in (0, 1):
            values = scores["probabilities"][scores["labels"] == label]
            counts, _ = np.histogram(values, bins=40, range=(0, 1))
            groups[str(label)] = {"count": len(values), "mean": float(values.mean()),
                                  "min": float(values.min()), "median": float(np.median(values)),
                                  "max": float(values.max()), "histogram": counts.tolist()}
    return {"hidden_dim": checkpoint["config"]["hidden_dim"],
            "transaction_feature_dim": checkpoint["transaction_feature_dim"], "groups": groups}


def main():
    parser = argparse.ArgumentParser(description="Install and verify the dashboard GNN environment")
    parser.add_argument("--build",choices=["auto","cpu","cu128"],default="auto")
    parser.add_argument("--preflight",action="store_true")
    args = parser.parse_args()
    if args.preflight:
        preflight()
    else:
        setup(args.build)
        run([PYTHON,"-u",__file__,"--preflight"])


if __name__ == "__main__":
    main()
