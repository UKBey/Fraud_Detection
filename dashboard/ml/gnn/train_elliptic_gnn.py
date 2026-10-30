"""Node classification over independent Elliptic time-step snapshots."""
import copy

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from gnn.graphsage_utils import require_gnn_dependencies, select_device, set_seed


def build_model(kind, input_dim, hidden_dim):
    import torch
    from torch_geometric.nn import SAGEConv, GCNConv, GATConv

    convolution = {"elliptic_graphsage": SAGEConv, "elliptic_gcn": GCNConv, "elliptic_gat": GATConv}[kind]
    class NodeClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = convolution(input_dim, hidden_dim)
            self.second = convolution(hidden_dim, hidden_dim)
            self.output = torch.nn.Linear(hidden_dim, 1)
            self.dropout = torch.nn.Dropout(0.2)

        def forward(self, x, edges):
            x = self.dropout(self.first(x, edges).relu())
            x = self.dropout(self.second(x, edges).relu())
            return self.output(x).squeeze(-1)
    return NodeClassifier()


def train_gnn(matrix, labels, known, masks, edges, params, kind):
    torch, _, _ = require_gnn_dependencies()
    set_seed(42, torch)
    device = select_device(params, torch)
    scaler = StandardScaler().fit(matrix[masks["train"]])
    matrix = scaler.transform(matrix).astype(np.float32)
    subsets = {}
    for name, mask in masks.items():
        nodes = np.flatnonzero(mask)
        mapping = np.full(len(mask), -1, dtype=np.int64)
        mapping[nodes] = np.arange(len(nodes))
        selected = mask[edges[0]] & mask[edges[1]]
        local_edges = mapping[edges[:, selected]]
        # Bitcoin flow is directed; use both directions for neighborhood aggregation.
        local_edges = np.concatenate([local_edges, local_edges[::-1]], axis=1).copy()
        subsets[name] = (torch.as_tensor(matrix[nodes], device=device), torch.as_tensor(local_edges, device=device),
                         torch.as_tensor(known[nodes], device=device), torch.as_tensor(labels[nodes], dtype=torch.float32, device=device))
    model = build_model(kind, matrix.shape[1], params["hidden_dim"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    x, graph, mask, y = subsets["train"]
    weight = float((int(mask.sum()) - int(y[mask].sum())) / int(y[mask].sum()))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    best_score, best_epoch, best_state, history = -1, None, None, []
    def predict(name):
        model.eval()
        x, graph, mask, _ = subsets[name]
        with torch.no_grad():
            return torch.sigmoid(model(x, graph)[mask]).cpu().numpy()
    for epoch in range(1, params["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x, graph)[mask], y[mask])
        loss.backward()
        optimizer.step()
        probabilities = predict("validation")
        score = float(average_precision_score(labels[masks["validation"] & known], probabilities))
        history.append({"epoch": epoch, "train_loss": float(loss.detach().cpu()), "validation_pr_auc": score})
        print(f"Epoch {epoch:03d} | loss={history[-1]['train_loss']:.6f} | val_pr_auc={score:.6f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy({key: value.cpu() for key, value in model.state_dict().items()})
    model.load_state_dict(best_state)
    validation, test = predict("validation"), predict("test")
    config = {**params, "device_used": str(device), "learning_rate": 0.001, "weight_decay": 0.0001, "seed": 42, "pos_weight_train_only": weight}
    checkpoint = {"model_state_dict": best_state, "model_kind": kind, "config": config, "input_dim": matrix.shape[1],
                  "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(), "best_epoch": best_epoch}
    return checkpoint, config, history, best_epoch, validation, test
