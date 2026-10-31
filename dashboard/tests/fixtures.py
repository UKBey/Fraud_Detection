"""Small complete sources for exercising every real model backend."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def make_legacy_artifacts(root, include_config=False):
    """Keep regression tests independent of archived user training history."""
    paths = dict(full='baseline_models/xgboost_test_metrics.json',
                 no_balance='no_balance_models/xgboost_no_balance_metrics.json',
                 behavioral='behavioral_models/behavioral_metrics.json',
                 graph='graph_baseline_models/graph_metrics.json')
    metrics = dict(precision=.5, recall=.5, f1_score=.5, pr_auc_average_precision=.5,
                   roc_auc=.5, accuracy_reference_only=.5, false_positives=1,
                   false_negatives=1, true_positives=1, true_negatives=1,
                   test_rows=4, test_fraud_rows=2, decision_threshold=.5)
    for relative in paths.values():
        path = Path(root)/'output/legacy'/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(metrics),encoding='utf-8')
    if include_config:
        from legacy.train_xgboost_baseline import DEFAULT_XGBOOST_CONFIG
        base = Path(root)/'output/legacy/baseline_models'
        (base/'feature_configuration.json').write_text(json.dumps({
            'xgboost_config_from_notebook':{**DEFAULT_XGBOOST_CONFIG,'nthread':1},
            'num_boost_round':3,'early_stopping_rounds':2}),encoding='utf-8')
    (Path(root)/'output/legacy/behavioral_models/behavioral_validation_metrics.json').write_text(json.dumps(metrics),encoding='utf-8')


def make_sources(root):
    root = Path(root)
    for directory in ('datasets/paysim','datasets/ieee_cis','datasets/eliptic'):
        (root/directory).mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(82)
    paysim = []
    for step in range(1,31):
        for j in range(8):
            fraud = int(j%4==0)
            amount = 100. if fraud else 10.+j
            paysim.append(dict(step=step,type='TRANSFER' if j%2==0 else 'CASH_OUT',amount=amount,
                nameOrig='C'+str(j),nameDest='C'+str((j+1)%8),oldbalanceOrg=100.,newbalanceOrig=100.-amount,
                oldbalanceDest=20.,newbalanceDest=20.+amount,isFraud=fraud,isFlaggedFraud=0))
    pd.DataFrame(paysim).to_csv(root/'datasets/paysim/fraud_data.csv',index=False)
    n=240
    ieee = pd.DataFrame(dict(TransactionID=np.arange(n),TransactionDT=np.arange(n)//4*60,
        TransactionAmt=np.where(np.arange(n)%4==0,1000.,10.),ProductCD=np.where(np.arange(n)%2==0,'W','C'),
        card1=np.arange(n)%8,card2=np.arange(n)%3,addr1=1,addr2=87,P_emaildomain='a.example',R_emaildomain='b.example',
        C1=np.arange(n)%4,D1=np.arange(n)%7,M1=np.where(np.arange(n)%4==0,'F','T'),M2='T',M3='F',M4='M0',
        V1=rng.normal(size=n),V2=rng.normal(size=n),isFraud=(np.arange(n)%4==0).astype(int)))
    ieee.to_csv(root/'datasets/ieee_cis/train_transaction.csv',index=False)
    pd.DataFrame(dict(TransactionID=np.arange(0,n,2),DeviceInfo='phone',DeviceType='mobile',id_01=np.arange(n//2)%5)).to_csv(root/'datasets/ieee_cis/train_identity.csv',index=False)
    rows,classes,edges=[],[],[]
    for step in range(1,50):
        for j in range(6):
            tx=step*100+j
            rows.append([tx,step,*rng.normal(size=165)])
            classes.append({'txId':tx,'class':'unknown' if j==5 else '1' if j%3==0 else '2'})
            if j:
                edges.append({'txId1':tx-1,'txId2':tx})
    pd.DataFrame(rows).to_csv(root/'datasets/eliptic/elliptic_txs_features.csv',header=False,index=False)
    pd.DataFrame(classes).to_csv(root/'datasets/eliptic/elliptic_txs_classes.csv',index=False)
    pd.DataFrame(edges).to_csv(root/'datasets/eliptic/elliptic_txs_edgelist.csv',index=False)


if __name__=='__main__':
    import sys
    make_sources(sys.argv[1])
