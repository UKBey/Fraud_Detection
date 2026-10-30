"""Train the first temporal-neighbor-sampled GraphSAGE transaction classifier.

Do not use this module to prepare data. Run prepare_graphsage_data.py first.
"""

from __future__ import annotations

import gc
import json

import numpy as np

from gnn.graphsage_config import default_config
from gnn.graphsage_model import build_graphsage_model
from gnn.graphsage_utils import (
    MODEL_DIRECTORY,
    batch_edge_attributes,
    best_f1_threshold,
    classification_metrics,
    load_graph_data,
    load_transaction_split,
    make_temporal_link_loader,
    require_gnn_dependencies,
    save_confusion_matrix,
    select_device,
    set_seed,
)


def evaluate(model, loader, transaction_split, device, torch):
    """Return raw probabilities and labels; threshold selection remains external."""
    model.eval()
    probabilities, labels = [], []
    with torch.no_grad():
        for batch in loader:
            attributes = batch_edge_attributes(transaction_split, batch.input_id, device, torch)
            batch = batch.to(device)
            logits = model(batch, attributes)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(batch.edge_label.detach().cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(labels).astype(np.uint8, copy=False)


def main():
    # A notebook can override this by defining GRAPHSAGE_CONFIG before %run -i.
    config = globals().get("GRAPHSAGE_CONFIG", default_config()).copy()
    torch, Data, LinkNeighborLoader = require_gnn_dependencies()
    set_seed(config["seed"], torch)
    device = select_device(config, torch)
    MODEL_DIRECTORY.mkdir(exist_ok=True)

    data, metadata = load_graph_data(torch, Data)
    train_split = load_transaction_split("train", torch)
    validation_split = load_transaction_split("validation", torch)
    train_loader = make_temporal_link_loader(data, train_split, config, LinkNeighborLoader, shuffle=True)
    validation_loader = make_temporal_link_loader(data, validation_split, config, LinkNeighborLoader, shuffle=False)
    model = build_graphsage_model(
        metadata["node_feature_dim"], metadata["transaction_feature_dim"], config
    ).to(device)

    positives = int(train_split["edge_label"].sum().item())
    negatives = int(train_split["rows"] - positives)
    if positives == 0:
        raise ValueError("The temporal train split contains no fraud transactions.")
    pos_weight = negatives / positives
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )

    history = []
    best_pr_auc = -np.inf
    best_epoch = None
    patience_count = 0
    checkpoint_file = MODEL_DIRECTORY / "best_graphsage_model.pt"
    print(f"Training GraphSAGE on {device}; train pos_weight={pos_weight:.6f}")

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        accumulated_loss = 0.0
        observed_rows = 0
        for batch_number, batch in enumerate(train_loader, start=1):
            attributes = batch_edge_attributes(train_split, batch.input_id, device, torch)
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch, attributes)
            loss = criterion(logits, batch.edge_label.float())
            loss.backward()
            optimizer.step()
            batch_rows = int(batch.edge_label.numel())
            accumulated_loss += float(loss.detach().cpu()) * batch_rows
            observed_rows += batch_rows
            if batch_number % 250 == 0:
                print(f"Epoch {epoch:03d}: {observed_rows:,}/{train_split['rows']:,} train transactions", flush=True)

        validation_probabilities, validation_labels = evaluate(
            model, validation_loader, validation_split, device, torch
        )
        threshold, validation_f1 = best_f1_threshold(validation_labels, validation_probabilities)
        validation_metrics, validation_matrix = classification_metrics(
            validation_labels, validation_probabilities, threshold, "validation"
        )
        epoch_record = {
            "epoch": epoch,
            "train_loss": accumulated_loss / max(observed_rows, 1),
            "validation_pr_auc": validation_metrics["pr_auc_average_precision"],
            "validation_roc_auc": validation_metrics["roc_auc"],
            "validation_f1": validation_f1,
            "validation_threshold": threshold,
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch:03d} | loss={epoch_record['train_loss']:.6f} | "
            f"val_pr_auc={epoch_record['validation_pr_auc']:.6f} | "
            f"val_f1={validation_f1:.6f}"
        )

        if validation_metrics["pr_auc_average_precision"] > best_pr_auc:
            best_pr_auc = validation_metrics["pr_auc_average_precision"]
            best_epoch = epoch
            patience_count = 0
            validation_metrics.update(
                {
                    "best_epoch": epoch,
                    "decision_threshold": threshold,
                    "threshold_selected_on": "validation_only",
                    "pos_weight_train_only": pos_weight,
                }
            )
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "node_feature_dim": metadata["node_feature_dim"],
                    "transaction_feature_dim": metadata["transaction_feature_dim"],
                    "best_epoch": epoch,
                    "best_validation_pr_auc": best_pr_auc,
                    "decision_threshold": threshold,
                    "pos_weight_train_only": pos_weight,
                },
                checkpoint_file,
            )
            (MODEL_DIRECTORY / "graphsage_validation_metrics.json").write_text(
                json.dumps(validation_metrics, indent=2), encoding="utf-8"
            )
            save_confusion_matrix(
                validation_matrix, MODEL_DIRECTORY / "graphsage_validation_confusion_matrix.csv"
            )
            (MODEL_DIRECTORY / "graphsage_selected_threshold.json").write_text(
                json.dumps(
                    {
                        "decision_threshold": threshold,
                        "selected_on": "validation_only",
                        "best_epoch": epoch,
                        "selection_metric": "average_precision",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            patience_count += 1
            if patience_count >= config["patience"]:
                print(f"Early stopping after epoch {epoch}; best epoch was {best_epoch}.")
                break

    (MODEL_DIRECTORY / "graphsage_training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (MODEL_DIRECTORY / "gnn.graphsage_config.json").write_text(
        json.dumps(
            {
                **config,
                "device_resolved_at_training": str(device),
                "pos_weight_train_only": pos_weight,
                "early_stopping_metric": "validation PR-AUC / average precision",
                "best_epoch": best_epoch,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    del train_loader, validation_loader, data
    gc.collect()
    print(f"GraphSAGE training complete. Best checkpoint: {checkpoint_file}")


if __name__ == "__main__":
    main()
