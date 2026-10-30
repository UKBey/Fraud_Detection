# Elliptic Bitcoin transaction dataset

Place the three original CSV files in this directory. The dashboard offers logistic
regression, Random Forest, XGBoost, CatBoost, LightGBM, graph-degree XGBoost,
GraphSAGE, GCN and GAT. Labels `1` (illicit) and `2` (licit) are mapped to 1
and 0; `unknown` is never treated as legitimate and is excluded from supervised
loss, threshold selection and metrics.

All models use 93 local transaction features. The time step is the 94th local
field and is used only for splitting; aggregated neighbor features are excluded
because their temporal provenance may include later information. Results from
earlier runs included one aggregate feature and should be rerun for this protocol.
The dashboard offers two distinct evaluation settings:

- Before step 43: train 1–28, validation 29–34, test 35–42; steps 43–49 are excluded.
- Post-change stress test: train 1–34, validation 35–42, test 43–49.

Both settings use the same source files, but their results are recorded and
displayed separately because their test sets differ. Previous `elliptic` runs
belong to the post-change stress setting. Class weights
come from labeled training examples; the decision threshold is selected on
validation only. These metrics describe labeled transactions, not the full
population of transactions.

Graph models use the complete graph snapshot for each step, including unlabeled
nodes, as an offline transductive task. Training, validation and test snapshots
are separate; edges are required to stay in the same time step. Same-step graph
connections and node features may not be available when a transaction first
arrives, so this is not a verified real-time or strict-prior evaluation. Edges
are used in both directions for GNN neighborhood aggregation; graph XGBoost uses
directed in/out degrees. Full-batch GNNs can require substantial CPU/GPU memory.

Elliptic is about illicit Bitcoin transactions, not necessarily payment fraud.
The input has no directly interpretable transaction amount or type, and the
dashboard displays those as unavailable. Download and usage are subject to the
original [dataset terms](https://www.kaggle.com/ellipticco/elliptic-data-set).
