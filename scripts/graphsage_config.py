"""Default configuration for the temporal GraphSAGE transaction baseline."""

from __future__ import annotations

from copy import deepcopy


DEFAULT_GRAPHSAGE_CONFIG = {
    "hidden_dim": 64,
    "num_layers": 2,
    "dropout": 0.20,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "batch_size": 2048,
    "neighbor_sizes": [15, 10],
    "epochs": 30,
    "patience": 5,
    "seed": 42,
    "device": "auto",  # "auto", "cpu", or "cuda"
    "num_workers": 0,
}


def default_config():
    """Return an independent editable copy for notebook use."""
    return deepcopy(DEFAULT_GRAPHSAGE_CONFIG)
