# IEEE-CIS Fraud Detection

Source: https://www.kaggle.com/competitions/ieee-fraud-detection/data

The competition requires Kaggle authentication and acceptance of its rules. Download
`train_transaction.csv` and place it in this directory, or run
`python dashboard/ml/tools/download_ieee_cis.py` after configuring Kaggle authentication and
accepting the competition rules. The helper preserves an existing file.

The dashboard trains IEEE-CIS XGBoost, balanced logistic regression and balanced
Random Forest on the same chronological 70/15/15 split of the
labelled training transactions. Its final 15% is an internal holdout; Kaggle's
`test_transaction.csv` has no public labels and is not used as a scored test set.
Transaction and card features are used. Missing values are imputed using training
data only for logistic regression and Random Forest, and logistic inputs are scaled
using training data only. Categorical values use train-fitted ordinal codes; logistic
coefficients are descriptive and should be interpreted cautiously for such fields.
The dashboard also offers IEEE-CIS Behavioral, Behavioral + Graph and GraphSAGE.
Behavioral adds the card proxy's strictly earlier transaction count and amount.
The graph variants also use relationships between a composite card/address proxy
and DeviceInfo from `train_identity.csv` when present, otherwise P_emaildomain.
Missing identifiers get transaction-specific nodes. DeviceInfo and email domain
are shared attributes, not unique devices or people; this is a proxy graph, not
the sender/receiver account graph available in PAYSim. Simultaneous transactions
are excluded from each other's history. GraphSAGE uses temporal neighbor sampling
and the same isolated environment as PAYSim GraphSAGE. All models use the same
chronological split; the decision threshold is selected on validation only.

CatBoost and LightGBM are also available as CPU models. They use the same base
transaction columns and split, with native handling of categorical fields.
CatBoost chooses its best iteration by validation ROC-AUC; LightGBM uses
validation average precision. Their F1 decision thresholds are selected on
validation. Set up their separate environment from the project root on Windows:

The separate `IEEE-CIS LightGBM Genişletilmiş` experiment uses the full V-series,
available identity and device columns, transaction amount/time transformations,
and strictly earlier card-proxy history. Identity rows are left-joined by ID;
missing identities remain in the dataset. Categories are fitted on train only,
and both early stopping and the decision threshold use validation only. It uses
the same temporal split as the other IEEE-CIS models and can require substantial
RAM. The anonymized V and identity fields do not establish their availability at
decision time; check the data provenance before using this for live scoring.

```powershell
python -m venv --system-site-packages .venv-ieee
.\.venv-ieee\Scripts\python.exe -m pip install numpy pandas scikit-learn catboost lightgbm
```
