"""Chronological blending, exhaustive voting/stacking search, frozen top-10 test."""
import csv
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from threadpoolctl import threadpool_limits

from dataset_adapters import ROOT
from prediction_artifacts import data_revision, replace_file

METHODS = ('hard','soft','stacking')


def save(path,value):
    path = Path(path);temp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');replace_file(temp,path)


def read_predictions(path,split):
    frame = pd.read_csv(path,dtype={'sample_id':str,'transaction_id':str},float_precision='round_trip')
    if not {'label','probability','step'}.issubset(frame):raise ValueError('Missing prediction columns: '+str(path))
    if 'sample_id' not in frame:
        frame['sample_id'] = frame.transaction_id if 'transaction_id' in frame else [f'{split}:{i}' for i in range(len(frame))]
    if frame.sample_id.isna().any() or frame.sample_id.duplicated().any() or not frame.label.isin([0,1]).all():
        raise ValueError('Prediction IDs or labels invalid: '+str(path))
    if not np.isfinite(frame.probability).all() or not frame.probability.between(0,1).all() or not np.isfinite(frame.step).all():
        raise ValueError('Prediction values invalid: '+str(path))
    return frame.sort_values(['step','sample_id'],kind='stable').set_index('sample_id')


def matrix(directories,split):
    reference,columns = None,[]
    for directory in directories:
        frame = read_predictions(Path(directory)/'artifacts'/f'{split}_predictions.csv',split)
        if reference is None:reference = frame
        if set(frame.index)!=set(reference.index):
            raise ValueError(f'Models scored different sample cohorts: {Path(directory).name} '
                             f'({len(frame)} samples; {len(reference.index.difference(frame.index))} missing IDs; '
                             f'{len(frame.index.difference(reference.index))} extra IDs).')
        frame = frame.reindex(reference.index)
        if not np.array_equal(frame.label,reference.label) or not np.array_equal(frame.step,reference.step):
            raise ValueError('Models disagree on labels or timestamps; results cannot be combined.')
        columns.append(frame.probability.to_numpy(dtype=np.float64))
    return reference,np.column_stack(columns)


def chronological_parts(frame):
    steps = np.sort(frame.step.unique())
    if len(steps)<3:raise ValueError('At least three distinct validation timestamps are needed for fit/threshold/ranking.')
    a = max(1,min(len(steps)-2,int(len(steps)*.5)))
    b = max(a+1,min(len(steps)-1,int(len(steps)*.75)))
    t = frame.step.to_numpy()
    parts = {'meta_fit':t<steps[a],'threshold':(t>=steps[a])&(t<steps[b]),'ranking':t>=steps[b]}
    for name,mask in parts.items():
        if np.unique(frame.label.to_numpy()[mask]).size!=2:raise ValueError(name+' needs both classes; use a larger chronological validation period.')
    return parts


def fit_blender(x,y):
    mean = x.mean(axis=0);scale = x.std(axis=0);scale[scale<1e-12] = 1.
    model = LogisticRegression(C=1.,solver='lbfgs',max_iter=200,random_state=42)
    model.fit((x-mean)/scale,y)
    if model.n_iter_.max()>=200:raise ValueError('Stacking/calibration did not converge; no misleading score was accepted.')
    return dict(mean=mean.tolist(),scale=scale.tolist(),coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]))


def blend(x,model):
    z = ((x-np.asarray(model['mean']))/np.asarray(model['scale']))@np.asarray(model['coef'])+model['intercept']
    return 1/(1+np.exp(-np.clip(z,-700,700)))


def threshold(y,score):
    p,r,t = precision_recall_curve(y,score)
    f1 = 2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-15)
    return float(t[np.argmax(f1)])


def measures(y,score,cut):
    positive = score>=cut;actual = y==1
    tp,fp,fn,tn = [int(a.sum()) for a in (positive&actual,positive&~actual,~positive&actual,~positive&~actual)]
    p = tp/(tp+fp) if tp+fp else 0.;r = tp/(tp+fn) if tp+fn else 0.
    return dict(precision=p,recall=r,f1_score=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                pr_auc_average_precision=float(average_precision_score(y,score)),true_positives=tp,false_positives=fp,false_negatives=fn,true_negatives=tn)


def best_base_model(records,validation,x,cuts):
    """Use raw base scores on the ensemble ranking window, before test access."""
    rank=chronological_parts(validation)['ranking'];y=validation.label.to_numpy(dtype=np.uint8)
    rows=[]
    for index,(record,cut) in enumerate(zip(records,cuts)):
        if cut is None or not np.isfinite(cut) or not 0<=cut<=1:raise ValueError('Invalid base-model reference threshold.')
        rows.append(dict(id='base:'+record['id'],run_id=record['id'],model=record['model'],dataset=record['dataset'],
            members=record['model_name'],member_index=index,size=1,method='base',threshold=float(cut),
            selection='validation ranking window; raw PR-AUC then F1; frozen base thresholds',
            **{'validation_'+k:v for k,v in measures(y[rank],x[rank,index],cut).items()}))
    return min(rows,key=lambda r:(-r['validation_pr_auc_average_precision'],-r['validation_f1_score'],r['model'],r['run_id']))


def prepare_validation(directory,root):
    directory = Path(directory);out = directory/'artifacts'
    record = json.loads((directory/'run.json').read_text(encoding='utf-8'))
    if record['status']!='completed' or record.get('catalog_version')!=2:
        raise ValueError('A completed common-catalog model is required: '+directory.name)
    revision = data_revision(record['dataset'],root)
    config = json.loads((out/'config.json').read_text(encoding='utf-8'))
    metadata = json.loads((out/'prediction_metadata.json').read_text()) if (out/'prediction_metadata.json').is_file() else {}
    stored = config.get('data_revision',metadata.get('data_revision'))
    if stored is not None and stored!=revision:raise ValueError('Dataset revision differs from a selected model: '+directory.name)
    missing_risk_ids = record['model']=='risk_rules' and record['dataset']=='ieee_cis' and any(
        p.is_file() and 'transaction_id' not in pd.read_csv(p,nrows=0).columns
        for p in (out/'validation_predictions.csv',out/'test_predictions.csv'))
    if not (out/'validation_predictions.csv').is_file() or stored is None or missing_risk_ids:
        python = record.get('python')
        if not python or not Path(python).is_file():raise ValueError('Original model interpreter is unavailable for validation recovery.')
        subprocess.run([python,'-u',str(ROOT/'dashboard/ml/replay_predictions.py'),str(directory)],check=True,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return record


def run(out,job,root=ROOT,prepare=True):
    out,root = Path(out),Path(root);out.mkdir(parents=True,exist_ok=True)
    params = dict(job['parameters']);params['min_size']=max(2,params.get('min_size',2))
    directories = [root/'output/runs'/rid for rid in job['depends_on']]
    records = []
    def progress(phase,done=0,total=0):
        save(out/'progress.json',dict(phase=phase,done=done,total=total))
    for index,directory in enumerate(directories):
        progress('validation_cache',index,len(directories))
        records.append(prepare_validation(directory,root) if prepare else json.loads((directory/'run.json').read_text()))
        progress('validation_cache',index+1,len(directories))
    if any(r['dataset']!=job['dataset'] for r in records) or len({r['model'] for r in records})!=len(records):
        raise ValueError('Select one run per model from the same dataset setting.')
    validation,x = matrix(directories,'validation')
    parts = chronological_parts(validation);y = validation.label.to_numpy(dtype=np.uint8)
    fit,tune,rank = (parts[k] for k in ('meta_fit','threshold','ranking'))
    count = len(records);methods = params['methods']
    lo,hi = params['min_size'],min(params['max_size'],count)
    total = sum(math.comb(count,k) for k in range(lo,hi+1))*len(methods)
    if not total:raise ValueError('No combinations match the requested size range.')
    protocol = dict(dataset=job['dataset'],members=[dict(id=r['id'],model=r['model'],name=r['model_name']) for r in records],
        parameters=params,protocol='chronological validation blending: first 50% time groups fit, next 25% threshold, final 25% ranking; final top 10 chosen before test access',
        validation_parts={k:dict(rows=int(m.sum()),positives=int(y[m].sum()),first_step=float(validation.step.to_numpy()[m].min()),last_step=float(validation.step.to_numpy()[m].max())) for k,m in parts.items()},
        hard_tie_policy='strict majority; ties are non-alerts',soft_policy='equal mean of per-model sigmoid-calibrated scores',
        stacking_policy='L2 logistic regression on base scores; no class reweighting; chronological held-out blending, not out-of-fold retraining',
        base_early_stopping_may_have_used_full_validation=True,total=total,test_used_for_selection=False)
    for member,directory in zip(protocol['members'],directories):
        path=directory/'artifacts/prediction_metadata.json'
        member['validation_provenance']=json.loads(path.read_text()) if path.is_file() else dict(provenance='captured during base-model evaluation')
    save(out/'config.json',protocol)
    rows=[];calibrators=[];calibrated=np.zeros_like(x)
    with threadpool_limits(limits=1):
        if 'soft' in methods:
            for j in range(count):
                calibrator = fit_blender(x[fit,j:j+1],y[fit]);calibrators.append(calibrator)
                calibrated[:,j] = blend(x[:,j:j+1],calibrator)
        member_cuts = [r.get('metrics',{}).get('decision_threshold',r.get('metrics',{}).get('frozen_validation_threshold')) for r in records]
        if any(c is None or not np.isfinite(c) or not 0<=c<=1 for c in member_cuts):
            raise ValueError('A base model has no valid saved decision threshold.')
        baseline=best_base_model(records,validation,x,member_cuts)
        save(out/'baseline.json',baseline)
        votes = x>=np.asarray(member_cuts)
        save(out/'calibration.json',dict(models=calibrators,hard_member_thresholds=member_cuts,hard_threshold_source='frozen base-model thresholds; fixed rules remain at 0.60'))
        for size in range(lo,hi+1):
            for members in itertools.combinations(range(count),size):
                selected=list(members)
                for method in methods:
                    meta=None
                    if method=='hard':
                        score=votes[:,selected].mean(axis=1);cut=float(np.nextafter(.5,1.))
                    elif method=='soft':
                        score=calibrated[:,selected].mean(axis=1);cut=threshold(y[tune],score[tune])
                    else:
                        meta=fit_blender(x[fit][:,selected],y[fit]);score=blend(x[:,selected],meta);cut=threshold(y[tune],score[tune])
                    result=measures(y[rank],score[rank],cut)
                    rows.append(dict(id=method+':'+','.join(map(str,members)),method=method,size=size,
                        members=', '.join(records[j]['model_name'] for j in members),member_indices=selected,threshold=cut,**{'validation_'+k:v for k,v in result.items()},meta=meta))
                    if len(rows)%25==0:
                        progress('search',len(rows),total)
                        print(f'Ensemble {len(rows):,}/{total:,} | size={size} | {method}',flush=True)
        rows.sort(key=lambda r:(-r['validation_pr_auc_average_precision'],-r['validation_f1_score'],r['size'],r['id']))
        finalists=rows[:min(10,len(rows))]
        for index,row in enumerate(rows,1):row['rank']=index
        # This frozen list is written before the test predictions or labels are read.
        save(out/'finalists.json',finalists)
        progress('final_test',0,len(finalists))
        test,tx=matrix(directories,'test');ty=test.label.to_numpy(dtype=np.uint8)
        if validation.index.intersection(test.index).size and not job['dataset'].startswith('paysim'):
            raise ValueError('Validation and test transaction identities overlap.')
        if float(validation.step.max())>=float(test.step.min()):raise ValueError('Validation and test time windows overlap.')
        baseline.update({'test_'+k:v for k,v in measures(ty,tx[:,baseline['member_index']],baseline['threshold']).items()})
        save(out/'baseline.json',baseline)
        test_calibrated=np.column_stack([blend(tx[:,j:j+1],c) for j,c in enumerate(calibrators)]) if calibrators else None
        for index,row in enumerate(finalists,1):
            members=row['member_indices']
            score=(tx[:,members]>=np.asarray(member_cuts)[members]).mean(axis=1) if row['method']=='hard' else test_calibrated[:,members].mean(axis=1) if row['method']=='soft' else blend(tx[:,members],row['meta'])
            row.update({'test_'+k:v for k,v in measures(ty,score,row['threshold']).items()})
            progress('final_test',index,len(finalists))
    save(out/'finalists.json',finalists)
    fields=['rank','id','method','size','members','threshold',*[f'{split}_{k}' for split in ('validation','test') for k in measures(np.array([0,1]),np.array([0.,1.]),.5)]]
    path=out/'results.csv';temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    replace_file(temp,path)
    best=finalists[0]
    summary={k.removeprefix('test_'):v for k,v in best.items() if k.startswith('test_')}
    summary.update(split='test',test_rows=len(test),test_fraud_rows=int(ty.sum()),ensemble_candidates=total,
                   best_validation_id=best['id'],test_used_for_selection=False,decision_threshold=best['threshold'],threshold_source='chronological_validation',
                   training_performed=False,meta_training_performed='stacking' in methods or 'soft' in methods)
    save(out/'test_metrics.json',summary);progress('completed',total,total)
    return out/'test_metrics.json'
