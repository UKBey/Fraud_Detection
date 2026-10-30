"""Run actual tiny training jobs, not mocked estimators, for a backend group."""
import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE),str(BASE/'ml')]
import numpy as np
import pandas as pd
from catalog import DATASETS, MODELS
from server import validate
from training import train


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--group',choices=['standard','boosting','gnn'],required=True)
    args=parser.parse_args()
    families = {'standard':['xgboost','behavioral_xgboost','graph_xgboost','logistic','forest','risk_rules','fixed_rules'],
                'boosting':['catboost','lightgbm','lightgbm_extended'],'gnn':['graphsage','gcn','gat']}[args.group]
    result=[]
    for dataset in DATASETS:
        for family in families:
            params={'rounds':3,'early_stopping':2,'max_depth':2,'learning_rate':.1} if MODELS[family]['kind']=='boosting' else {'epochs':1,'batch_size':32,'hidden_dim':8} if MODELS[family]['kind']=='gnn' else {'trees':3,'max_depth':2,'min_samples_leaf':1} if family=='forest' else {'max_iter':40} if family=='logistic' else {}
            _,params=validate(dict(dataset=dataset,model=family,parameters=dict(device='cpu',**params)))
            out=args.root/'smoke_results'/dataset/family
            try:
                metric=train(out,dataset,family,params,args.root)
                m=json.loads(metric.read_text(encoding='utf-8'))
                prediction=pd.read_csv(out/'test_predictions.csv',float_precision='round_trip')
                threshold=m.get('decision_threshold',m.get('frozen_validation_threshold'))
                assert len(prediction)==m['test_rows']
                assert np.isfinite(prediction.probability).all()
                positive=prediction.probability>=threshold
                assert int(((prediction.label==1)&positive).sum())==m['true_positives']
                assert int(((prediction.label==0)&positive).sum())==m['false_positives']
                from analysis import analyze
                analysis = analyze(out/'test_predictions.csv',threshold)
                assert analysis['tp']==m['true_positives'] and analysis['fp']==m['false_positives']
                config=json.loads((out/'config.json').read_text(encoding='utf-8'))
                if dataset=='paysim_no_balance':
                    assert not any('balance' in c.lower() for c in config['features'])
                result.append(dict(dataset=dataset,model=family,status='passed',test_rows=m['test_rows']))
                print('SMOKE PASS',dataset,family,flush=True)
            except Exception as error:
                import traceback
                traceback.print_exc()
                result.append(dict(dataset=dataset,model=family,status='failed',error=str(error)))
    (args.root/f'smoke_{args.group}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    assert all(r['status']=='passed' for r in result),[r for r in result if r['status']!='passed']


if __name__=='__main__':
    main()
