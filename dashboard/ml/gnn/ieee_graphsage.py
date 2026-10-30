"""Temporal GraphSAGE for IEEE-CIS card and device/domain proxy nodes."""
import copy

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

from gnn.graphsage_model import build_graphsage_model
from gnn.graphsage_utils import (batch_edge_attributes, make_temporal_link_loader,
                             require_gnn_dependencies, select_device, set_seed)
from legacy.evaluate_graphsage import predict


def train_graphsage(frame, encoded, labels, masks, params):
    torch, Data, LinkNeighborLoader = require_gnn_dependencies()
    from torch_geometric import typing
    if not typing.WITH_EDGE_TIME_NEIGHBOR_SAMPLE:
        raise ImportError("Temporal sampling requires compatible pyg-lib; run dashboard/ml/gnn/gnn_runtime.py setup.")
    config = {**params, "seed": 42, "num_layers": 2, "dropout": 0.2,
              "learning_rate": 0.001, "weight_decay": 0.0001, "neighbor_sizes": [10, 5], "num_workers": 0}
    set_seed(42, torch)
    device = select_device(config, torch)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    train_values = imputer.fit_transform(encoded.loc[masks["train"]])
    scaler.fit(train_values)
    attributes = scaler.transform(imputer.transform(encoded)).astype(np.float32)
    if params.get('shared_nodes'):
        codes, nodes = pd.factorize(pd.concat([frame['_card'],frame['_peer']],ignore_index=True),sort=False)
        endpoints = torch.tensor(np.stack([codes[:len(frame)],codes[len(frame):]]),dtype=torch.long)
        node_count = len(nodes)
    else:
        card, card_values = pd.factorize(frame["_card"], sort=False)
        peer, peer_values = pd.factorize(frame["_peer"], sort=False)
        endpoints = torch.tensor(np.stack([card, peer + len(card_values)]), dtype=torch.long)
        node_count = len(card_values)+len(peer_values)
    times = torch.as_tensor(frame["TransactionDT"].to_numpy(dtype=np.int64))
    graph = Data(x=torch.ones((node_count, 1)),
                 edge_index=torch.cat([endpoints, endpoints.flip(0)], dim=1),
                 edge_time=torch.cat([times, times]))
    splits = {}
    for name, mask in masks.items():
        splits[name] = {"edge_label_index": endpoints[:, mask], "edge_label": torch.tensor(labels[mask], dtype=torch.float32),
                        "edge_label_time": times[mask] - 1, "edge_attr": attributes[mask], "rows": int(mask.sum())}
    loaders = {name: make_temporal_link_loader(graph, split, config, LinkNeighborLoader, shuffle=name == "train")
               for name, split in splits.items()}
    model = build_graphsage_model(1, attributes.shape[1], config).to(device)
    weight = float((masks["train"].sum() - labels[masks["train"]].sum()) / labels[masks["train"]].sum())
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    history, best_score, best_state, best_epoch = [], -1, None, None
    for epoch in range(1, params["epochs"] + 1):
        model.train()
        loss_sum, seen = 0., 0
        for batch in loaders["train"]:
            attr = batch_edge_attributes(splits["train"], batch.input_id, device, torch)
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch, attr), batch.edge_label.float())
            loss.backward()
            optimizer.step()
            seen += batch.edge_label.numel()
            loss_sum += loss.item() * batch.edge_label.numel()
            if seen % (params["batch_size"] * 250) == 0:
                print(f"Epoch {epoch:03d}: {seen:,}/{splits['train']['rows']:,} train transactions", flush=True)
        val_scores, val_labels = predict(model, loaders["validation"], splits["validation"], device, torch)
        score = float(average_precision_score(val_labels, val_scores))
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "validation_pr_auc": score})
        print(f"Epoch {epoch:03d} | loss={loss_sum / seen:.6f} | val_pr_auc={score:.6f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy({key: value.cpu() for key, value in model.state_dict().items()})
    model.load_state_dict(best_state)
    val_scores, _ = predict(model, loaders["validation"], splits["validation"], device, torch)
    probabilities, _ = predict(model, loaders["test"], splits["test"], device, torch)
    checkpoint = {"model_state_dict": best_state, "config": config, "best_epoch": best_epoch,
                  "node_feature_dim": 1, "transaction_feature_dim": attributes.shape[1],
                  "imputer_statistics": imputer.statistics_.tolist(), "scaler_mean": scaler.mean_.tolist(),
                  "scaler_scale": scaler.scale_.tolist(), "pos_weight_train_only": weight}
    return checkpoint, config, history, best_epoch, val_scores, probabilities
