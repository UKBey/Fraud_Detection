"""A small GraphSAGE encoder plus directed-transaction classifier."""

from __future__ import annotations


def build_graphsage_model(node_feature_dim, transaction_feature_dim, config):
    """Create the model lazily so data preparation works without PyTorch installed."""
    try:
        import torch
        from torch import nn
        from torch_geometric.nn import SAGEConv, GCNConv, GATConv
    except ImportError as error:
        raise ImportError("Install PyTorch and PyTorch Geometric before training GraphSAGE.") from error

    class GraphSAGETransactionClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            hidden_dim = config["hidden_dim"]
            num_layers = config["num_layers"]
            if num_layers < 1:
                raise ValueError("num_layers must be at least 1.")
            dimensions = [node_feature_dim, *([hidden_dim] * num_layers)]
            convolution = {'graphsage': SAGEConv, 'gcn': GCNConv, 'gat': GATConv}[config.get('architecture','graphsage')]
            self.convolutions = nn.ModuleList(
                convolution(dimensions[index], dimensions[index + 1])
                for index in range(num_layers)
            )
            self.dropout = nn.Dropout(config["dropout"])
            self.classifier = nn.Sequential(
                nn.Linear(2 * hidden_dim + transaction_feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(config["dropout"]),
                nn.Linear(hidden_dim, 1),
            )

        def encode(self, x, edge_index):
            for convolution in self.convolutions:
                x = convolution(x, edge_index).relu()
                x = self.dropout(x)
            return x

        def forward(self, batch, transaction_attributes):
            embeddings = self.encode(batch.x, batch.edge_index)
            sender_index, receiver_index = batch.edge_label_index
            representation = torch.cat(
                [embeddings[sender_index], embeddings[receiver_index], transaction_attributes],
                dim=-1,
            )
            return self.classifier(representation).squeeze(-1)

    return GraphSAGETransactionClassifier()
