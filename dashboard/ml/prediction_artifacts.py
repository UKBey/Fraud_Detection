"""Stable sample identities and validation/test prediction export."""
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd


def replace_file(source,target):
    # Windows indexers/antivirus can briefly hold the destination open.
    for attempt in range(10):
        try:
            Path(source).replace(target)
            return
        except PermissionError:
            if attempt==9:raise
            time.sleep(.05*(attempt+1))


def data_revision(dataset, root):
    root = Path(root)
    paths = ([root/f'output/data/paysim/splits/{s}.csv' for s in ('train','validation','test')] if dataset.startswith('paysim') else
             [root/'datasets/ieee_cis/train_transaction.csv',root/'datasets/ieee_cis/train_identity.csv'] if dataset=='ieee_cis' else
             [root/'datasets/eliptic'/f'elliptic_txs_{s}.csv' for s in ('features','classes','edgelist')])
    files = [(p.relative_to(root).as_posix(),p.stat().st_size,p.stat().st_mtime_ns) for p in paths if p.is_file()]
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()


def prediction_frame(context, labels, probabilities, split):
    frame = context.copy().reset_index(drop=True)
    frame.drop(columns=['row','sample_id','label','probability'],errors='ignore',inplace=True)
    frame.insert(0,'row',np.arange(len(frame)))
    frame['sample_id'] = frame.transaction_id.astype(str) if 'transaction_id' in frame else [f'{split}:{i}' for i in range(len(frame))]
    frame['label'] = np.asarray(labels,dtype=np.uint8)
    frame['probability'] = np.asarray(probabilities,dtype=np.float64)
    if frame.sample_id.duplicated().any() or len(frame)!=len(labels) or not np.isin(labels,[0,1]).all():
        raise ValueError('Prediction identities or labels are invalid.')
    if not np.isfinite(frame.probability).all() or not frame.probability.between(0,1).all():
        raise ValueError('Prediction scores must be finite in [0,1].')
    return frame


def export_predictions(out, context, labels, probabilities, split):
    path = Path(out)/f'{split}_predictions.csv'
    frame = prediction_frame(context,labels,probabilities,split)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    frame.to_csv(temporary,index=False,float_format='%.17g')
    replace_file(temporary,path)
    return frame
