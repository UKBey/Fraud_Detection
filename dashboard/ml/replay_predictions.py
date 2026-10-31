"""Recover validation predictions from saved models without fitting base models."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_adapters import ROOT, load
from prediction_artifacts import data_revision, export_predictions, replace_file
from training import encode


def gnn_scores(payload, encoded, labels, masks, checkpoint, family, dataset):
    from gnn.graphsage_utils import require_gnn_dependencies, select_device, make_temporal_link_loader, set_seed
    torch,Data,Loader = require_gnn_dependencies()
    set_seed(42,torch)
    config = dict(checkpoint['config'],device='auto')
    device = select_device(config,torch)
    values = encoded.to_numpy(dtype=np.float32,copy=True)
    missing = np.isnan(values)
    if missing.any():
        stats = np.asarray(checkpoint['imputer_statistics'])
        values[missing] = np.broadcast_to(stats,values.shape)[missing]
    values -= np.asarray(checkpoint['scaler_mean'])
    values /= np.asarray(checkpoint['scaler_scale'])
    if dataset.startswith('elliptic'):
        from gnn.train_elliptic_gnn import build_model
        model = build_model('elliptic_'+family,values.shape[1],config['hidden_dim']).to(device)
        model.load_state_dict(checkpoint['model_state_dict']);model.eval()
        result = {}
        edges = payload['edges']
        for split in ('validation','test'):
            mask = payload['masks'][split]
            nodes = np.flatnonzero(mask)
            mapping = np.full(len(mask),-1,dtype=np.int64);mapping[nodes] = np.arange(len(nodes))
            local = mapping[edges[:,mask[edges[0]]&mask[edges[1]]]]
            local = np.concatenate([local,local[::-1]],axis=1).copy()
            with torch.no_grad():
                logits = model(torch.as_tensor(values[nodes],device=device),torch.as_tensor(local,device=device))
                result[split] = torch.sigmoid(logits[torch.as_tensor(payload['known'][nodes],device=device)]).cpu().numpy()
        return result
    from gnn.graphsage_model import build_graphsage_model
    from legacy.evaluate_graphsage import predict
    if config.get('shared_nodes'):
        codes,nodes = pd.factorize(pd.concat([payload._card,payload._peer],ignore_index=True),sort=False)
        ends = torch.tensor(np.stack([codes[:len(payload)],codes[len(payload):]]),dtype=torch.long)
        count = len(nodes)
    else:
        a,av = pd.factorize(payload._card,sort=False);b,bv = pd.factorize(payload._peer,sort=False)
        ends = torch.tensor(np.stack([a,b+len(av)]),dtype=torch.long);count = len(av)+len(bv)
    times = torch.tensor(payload.TransactionDT.to_numpy(dtype=np.int64))
    graph = Data(x=torch.ones((count,1)),edge_index=torch.cat([ends,ends.flip(0)],dim=1),edge_time=torch.cat([times,times]))
    model = build_graphsage_model(1,values.shape[1],config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    result = {}
    for split in ('validation','test'):
        mask = masks[split]
        part = dict(edge_label_index=ends[:,mask],edge_label=torch.tensor(labels[mask],dtype=torch.float32),
                    edge_label_time=times[mask]-1,edge_attr=values[mask],rows=int(mask.sum()))
        loader = make_temporal_link_loader(graph,part,config,Loader,False)
        result[split] = predict(model,loader,part,device,torch)[0]
    return result


def recover(directory,root=ROOT):
    directory,root = Path(directory),Path(root)
    record = json.loads((directory/'run.json').read_text(encoding='utf-8'))
    out = directory/'artifacts'
    config = json.loads((out/'config.json').read_text(encoding='utf-8'))
    dataset,family = record['dataset'],record['model']
    revision = data_revision(dataset,root)
    if config.get('data_revision',revision)!=revision:
        raise ValueError('Source files differ from the training revision; validation cannot be reconstructed safely.')
    print(f'Recovering {dataset}/{family} predictions from checkpoint; no base-model fitting.',flush=True)
    if family=='fixed_rules':
        from rules.fixed_rule_model import policy
        from rules.run_fixed_rules import run
        policy_path = out/'rules.fixed_rule_model.json'
        if not policy_path.exists():policy_path = out/'fixed_rule_model.json'
        if json.loads(policy_path.read_text())!=policy():
            raise ValueError('Saved fixed policy differs from the current policy; do not mix versions.')
        with tempfile.TemporaryDirectory(dir=out) as temp:
            run(temp,dataset,root,split='validation',evaluate=True)
            validation = pd.read_csv(Path(temp)/'validation_predictions.csv',float_precision='round_trip')
            run(temp,dataset,root,evaluate=True)
            test = pd.read_csv(Path(temp)/'test_predictions.csv',float_precision='round_trip')
    elif family=='risk_rules':
        from rules.risk_adapters import load as load_risk
        from rules.risk_algorithm import supervised_scores
        x,y,masks,context = load_risk(dataset,root)
        saved = json.loads((out/'risk_model.json').read_text())
        if list(x)!=saved['features']:raise ValueError('Risk adapter features changed.')
        from prediction_artifacts import prediction_frame
        validation,test = [prediction_frame(context.loc[masks[s]],y[masks[s]],supervised_scores(x.loc[masks[s]].to_numpy(),saved['reference']),s) for s in ('validation','test')]
    else:
        x,y,masks,context,payload,_ = load(dataset,family,root)
        if list(x)!=config['features']:raise ValueError('Adapter feature names/order differ from the checkpoint.')
        encoded,categories = encode(x,masks['train'],config['categorical_train_values'])
        if family in ('graphsage','gcn','gat'):
            import torch
            checkpoint = torch.load(out/'model.pt',map_location='cpu',weights_only=True)
            predictions = gnn_scores(payload,encoded,y,masks,checkpoint,family,dataset)
        else:
            native = encoded.copy()
            for c in categories:
                values = x[c].astype('string')
                native[c] = pd.Categorical(values,categories=categories[c]) if family.startswith('lightgbm') else values.fillna('__missing__').astype(str)
            if family in ('xgboost','behavioral_xgboost','graph_xgboost'):
                import xgboost as xgb
                model = xgb.Booster();model.load_model(out/'model.json')
                best = json.loads((out/'test_metrics.json').read_text())['best_iteration_from_validation']
                predictions = {s:model.predict(xgb.DMatrix(encoded.loc[masks[s]]),iteration_range=(0,best)) for s in ('validation','test')}
            elif family=='catboost':
                from catboost import CatBoostClassifier
                model = CatBoostClassifier();model.load_model(str(out/'model.cbm'))
                predictions = {s:model.predict_proba(native.loc[masks[s]])[:,1] for s in ('validation','test')}
            elif family.startswith('lightgbm'):
                import lightgbm as lgb
                model = lgb.Booster(model_file=str(out/'model.txt'))
                predictions = {s:model.predict(native.loc[masks[s]]) for s in ('validation','test')}
            else:
                import joblib
                model = joblib.load(out/'model.joblib')
                predictions = {s:model.predict_proba(native.loc[masks[s]])[:,1] for s in ('validation','test')}
        from prediction_artifacts import prediction_frame
        validation,test = [prediction_frame(context.loc[masks[s]],y[masks[s]],predictions[s],s) for s in ('validation','test')]
    stored = pd.read_csv(out/'test_predictions.csv',float_precision='round_trip')
    stochastic = family in ('graphsage','gcn','gat') and not dataset.startswith('elliptic')
    same_scores = len(stored)==len(test) and np.allclose(stored.probability,test.probability,rtol=1e-5,atol=1e-7)
    if len(stored)!=len(test) or not np.array_equal(stored.label,test.label) or not np.array_equal(stored.step,test.step) or not (same_scores or stochastic):
        raise ValueError('Checkpoint replay does not reproduce saved test predictions; no validation cache was accepted.')
    if 'transaction_id' in stored and not np.array_equal(stored.transaction_id.astype(str),test.transaction_id.astype(str)):
        raise ValueError('Checkpoint replay transaction IDs differ.')
    repair_risk_ids = family=='risk_rules' and dataset=='ieee_cis' and 'transaction_id' not in stored
    if repair_risk_ids:
        if not np.array_equal(stored.type.astype(str),test.type.astype(str)) or not np.allclose(stored.amount,test.amount,rtol=1e-12,atol=1e-12):
            raise ValueError('Legacy risk transaction context differs; identities cannot be restored safely.')
    if revision!=data_revision(dataset,root):raise ValueError('Sources changed during replay.')
    if repair_risk_ids:
        # Restore metadata only after replay verifies row order; keep saved scores intact.
        export_predictions(out,stored.assign(transaction_id=test.transaction_id),stored.label,stored.probability,'test')
    export_predictions(out,validation,validation.label,validation.probability,'validation')
    metadata = dict(data_revision=revision,provenance='native_revision_verified' if 'data_revision' in config else 'historical_revision_unknown; checkpoint replay checked against saved test cohort',
                    test_cohort_verified=True,test_scores_reproduced=same_scores,stochastic_neighbors_redrawn=stochastic,
                    legacy_risk_test_ids_restored=repair_risk_ids)
    path = out/'prediction_metadata.json';temp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(metadata,indent=2),encoding='utf-8');replace_file(temp,path)
    print('Validation cache recovered; base model and original metrics unchanged.',flush=True)


if __name__=='__main__':
    recover(Path(sys.argv[1]))
