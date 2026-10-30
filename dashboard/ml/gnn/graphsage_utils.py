"""Shared loading, dependency, temporal-sampling, and metric utilities."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIRECTORY = PROJECT_ROOT / "output/data/paysim/graphsage"
MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/graphsage_models"
METADATA_FILE = DATA_DIRECTORY / "graphsage_data_metadata.json"


def require_gnn_dependencies():
    """Import optional GNN dependencies only when a GNN operation is requested."""
    try:
        import torch
        from torch_geometric.data import Data
        from torch_geometric.loader import LinkNeighborLoader
    except ImportError as error:
        raise ImportError(
            "GraphSAGE requires PyTorch, PyTorch Geometric and an edge-temporal "
            "sampling capable pyg-lib build. Run python dashboard/ml/gnn/gnn_runtime.py "
            "to prepare the compatible environment."
        ) from error
    return torch, Data, LinkNeighborLoader


def load_json(file_path: Path):
    with file_path.open(encoding="utf-8") as file:
        return json.load(file)


def load_metadata():
    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Prepared GraphSAGE artifacts are missing: {METADATA_FILE}. "
            "Start a new GraphSAGE run from the dashboard catalog."
        )
    return load_json(METADATA_FILE)


def set_seed(seed: int, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(config, torch):
    requested = config["device"]
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' was requested, but CUDA is not available.")
    return torch.device(requested)


def _numpy_tensor(path: Path, torch):
    """Use copy-on-write mapping so tensors cannot modify the source artifacts."""
    array = np.load(path, mmap_mode="c")
    return torch.from_numpy(array)


def load_graph_data(torch, Data):
    """Load the full time-stamped message graph with a leakage-safe constant node feature."""
    metadata = load_metadata()
    edge_index = _numpy_tensor(DATA_DIRECTORY / metadata["message_graph"]["edge_index_file"], torch)
    edge_time = _numpy_tensor(DATA_DIRECTORY / metadata["message_graph"]["edge_time_file"], torch).long()
    # Constant features prevent future aggregate statistics from becoming static node inputs.
    x = torch.ones((metadata["node_count"], 1), dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_time=edge_time), metadata


def load_transaction_split(split_name: str, torch):
    """Load transaction labels, temporal query times, and classifier attributes for one split."""
    metadata = load_metadata()
    split = metadata["splits"][split_name]
    return {
        "edge_label_index": _numpy_tensor(DATA_DIRECTORY / split["edge_label_index_file"], torch),
        "edge_label": _numpy_tensor(DATA_DIRECTORY / split["edge_label_file"], torch),
        "edge_label_time": _numpy_tensor(DATA_DIRECTORY / split["edge_label_time_file"], torch).floor().long(),
        # Keep attributes memory-mapped and gather only the current LinkNeighborLoader batch.
        "edge_attr": np.load(DATA_DIRECTORY / split["edge_attr_file"], mmap_mode="r"),
        "rows": split["rows"],
        "fraud_rows": split["fraud_rows"],
    }


def make_temporal_link_loader(data, transaction_split, config, LinkNeighborLoader, shuffle):
    """Create a strict-prior temporal neighbor sampler for transaction classification.

    Edge timestamps are integer steps. Each labelled transaction at t has label time
    t-1 (the floor of the stored t-0.5), so integer-only sampling kernels can only
    select message edges with a step strictly below t.
    Consequently, neither the labelled edge itself nor any same-step/future edge can
    enter its GraphSAGE receptive field.
    """
    return LinkNeighborLoader(
        data=data,
        num_neighbors=config["neighbor_sizes"],
        edge_label_index=transaction_split["edge_label_index"],
        edge_label=transaction_split["edge_label"],
        edge_label_time=transaction_split["edge_label_time"],
        time_attr="edge_time",
        batch_size=config["batch_size"],
        shuffle=shuffle,
        neg_sampling=None,
        num_workers=config["num_workers"],
        is_sorted=False,
    )


def batch_edge_attributes(transaction_split, input_id, device, torch):
    """Gather classifier-only transaction attributes for sampled seed edges."""
    indices = input_id.detach().cpu().numpy()
    return torch.as_tensor(np.asarray(transaction_split["edge_attr"][indices]), device=device)


def best_f1_threshold(labels, probabilities):
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1_values = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_index = int(np.nanargmax(f1_values[:-1]))
    return float(thresholds[best_index]), float(f1_values[best_index])


def classification_metrics(labels, probabilities, threshold, split_name):
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    predictions = (probabilities >= threshold).astype(np.uint8)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    metrics = {
        "split": split_name,
        f"{split_name}_rows": int(len(labels)),
        f"{split_name}_fraud_rows": int(labels.sum()),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1_score": float(f1_score(labels, predictions, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "accuracy_reference_only": float(accuracy_score(labels, predictions)),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_positives": int(matrix[1, 1]),
        "true_negatives": int(matrix[0, 0]),
    }
    return metrics, matrix


def save_confusion_matrix(matrix, file_path: Path):
    import pandas as pd

    pd.DataFrame(
        matrix,
        index=["actual_normal", "actual_fraud"],
        columns=["predicted_normal", "predicted_fraud"],
    ).to_csv(file_path)
