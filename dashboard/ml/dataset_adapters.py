"""Dataset-specific feature extraction for the common model families."""
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BALANCES = ['oldbalanceOrg','newbalanceOrig','oldbalanceDest','newbalanceDest']
SPLITS = ('train','validation','test')
GNN = ('graphsage','gcn','gat')


@contextmanager
def preparation_lock(root):
    path = Path(root)/'output/data/paysim/prepare.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic()+3600
    while True:
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(handle, str(os.getpid()).encode())
            os.close(handle)
            break
        except FileExistsError:
            import psutil
            try:
                owner = int(path.read_text())
                if not psutil.pid_exists(owner):
                    path.unlink(missing_ok=True)
                    continue
            except (ValueError, OSError):
                pass
            if time.monotonic()>deadline:
                raise TimeoutError('PAYSim hazırlama kilidi açılamadı; çalışan hazırlığı kontrol edin.')
            time.sleep(1)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def prepare_paysim(root=ROOT, family='xgboost'):
    """Build prerequisites from raw CSV, without requiring any prior trained model."""
    root = Path(root)
    base = root/'output/data/paysim'
    needs_history = family in ('behavioral_xgboost','graph_xgboost','lightgbm_extended')
    needs_graph = family in ('graph_xgboost','lightgbm_extended')
    with preparation_lock(root):
        if not all((base/'splits'/f'{s}.csv').is_file() for s in SPLITS):
            import tools.split_dataset_by_time as split
            split.DATA_FILE = root/'datasets/paysim/fraud_data.csv'
            split.SPLITS_DIRECTORY = base/'splits'
            split.SPLITS_DIRECTORY.mkdir(parents=True, exist_ok=True)
            split.main()
        for needed, name, module_name in ((needs_history,'behavioral','features.build_behavioral_features'),
                                          (needs_graph,'graph','features.build_graph_features')):
            if not needed:
                continue
            directory = base/name
            if all((directory/f'{s}_{name}.csv').is_file() for s in SPLITS):
                continue
            import importlib
            builder = importlib.import_module(module_name)
            builder.DATA_FILE = root/'datasets/paysim/fraud_data.csv'
            builder.SPLITS_DIRECTORY = base/'splits'
            builder.SPLIT_SUMMARY_FILE = base/'splits/split_summary.csv'
            builder.FEATURE_DIRECTORY = directory
            directory.mkdir(parents=True, exist_ok=True)
            builder.CACHE_FILE = directory/f'{name}_history_cache.sqlite'
            builder.main()


def _paysim(dataset, family, root):
    prepare_paysim(root, family)
    include_balance = dataset == 'paysim'
    history = family in ('behavioral_xgboost','graph_xgboost','lightgbm_extended')
    graph = family in ('graph_xgboost','lightgbm_extended')
    features, frames = [], []
    for name in SPLITS:
        columns = ['step','type','amount','isFraud'] + (BALANCES if include_balance else [])
        if family in GNN:
            columns += ['nameOrig','nameDest']
        raw = pd.read_csv(root/f'output/data/paysim/splits/{name}.csv', usecols=columns,
                          dtype={c:'float32' for c in ['amount',*BALANCES]})
        x = raw[['step','type','amount',*(BALANCES if include_balance else [])]].copy()
        for needed, group in ((history,'behavioral'),(graph,'graph')):
            if needed:
                path = root/f'output/data/paysim/{group}/{name}_{group}.csv'
                head = pd.read_csv(path,nrows=0).columns
                extra = [c for c in head if c not in ('step','type','amount','isFraud','nameOrig','nameDest','isFlaggedFraud') and c not in BALANCES]
                cached = pd.read_csv(path,usecols=['step','amount','isFraud',*extra])
                if len(cached)!=len(raw) or not np.array_equal(cached.step, raw.step) or not np.array_equal(cached.isFraud, raw.isFraud) or not np.allclose(cached.amount,raw.amount,rtol=1e-6):
                    raise ValueError(f'PAYSim {group} önbelleği kaynak bölmeyle uyuşmuyor: {name}')
                x = pd.concat([x,cached[extra].astype('float32')],axis=1)
        features.append(x)
        raw['_split'] = name
        frames.append(raw)
    frame = pd.concat(frames,ignore_index=True)
    x = pd.concat(features,ignore_index=True)
    masks = {name: frame._split.to_numpy()==name for name in SPLITS}
    context = frame[['step','type','amount']].copy()
    payload = None
    if family in GNN:
        payload = pd.DataFrame({'_card':frame.nameOrig.astype('string'), '_peer':frame.nameDest.astype('string'),
                                'TransactionDT':frame.step.astype('int64')})
    return x,frame.isFraud.to_numpy(),masks,context,payload,{'balance_included':include_balance,'protocol':'strict-prior history; identical PAYSim step splits','graph_shared_nodes':True}


def _ieee(family,root):
    from legacy.train_ieee_cis import FEATURES
    directory = root/'datasets/ieee_cis'
    path = directory/'train_transaction.csv'
    head = pd.read_csv(path,nrows=0).columns
    names = [c for c in FEATURES if c in head]
    extended = family=='lightgbm_extended'
    if extended:
        names += [c for c in head if c.startswith('V') and c[1:].isdigit()]
    frame = pd.read_csv(path,usecols=['TransactionID','isFraud',*names],low_memory=False)
    if frame.TransactionID.isna().any() or frame.TransactionID.duplicated().any():
        raise ValueError('IEEE-CIS işlem kimlikleri eksik veya tekrar ediyor.')
    frame = frame.sort_values(['TransactionDT','TransactionID'],kind='stable').reset_index(drop=True)
    times = frame.TransactionDT.to_numpy()
    a,b = times[int(len(times)*.70)],times[int(len(times)*.85)]
    masks = {'train':times<a,'validation':(times>=a)&(times<b),'test':times>=b}
    contextual = family in ('behavioral_xgboost','graph_xgboost','lightgbm_extended',*GNN)
    if contextual:
        from features.ieee_cis_features import add_history_features
        names += add_history_features(frame,directory,family!='behavioral_xgboost')
    if extended:
        identity_path = directory/'train_identity.csv'
        if not identity_path.is_file():
            raise FileNotFoundError('Extended LightGBM için IEEE-CIS train_identity.csv gerekli.')
        identity = pd.read_csv(identity_path,low_memory=False)
        if identity.TransactionID.isna().any() or identity.TransactionID.duplicated().any():
            raise ValueError('IEEE-CIS identity kimlikleri geçersiz.')
        extra = [c for c in identity if c.startswith('id_') or c in ('DeviceType','DeviceInfo')]
        frame = frame.merge(identity[['TransactionID',*extra]],on='TransactionID',how='left',sort=False,validate='one_to_one')
        names += extra
        frame['amount_log1p'] = np.log1p(frame.TransactionAmt.clip(lower=0))
        frame['amount_fraction'] = frame.TransactionAmt-np.floor(frame.TransactionAmt)
        frame['relative_hour'] = (frame.TransactionDT//3600)%24
        frame['identity_missing_count'] = frame[extra].isna().sum(axis=1)
        names += ['amount_log1p','amount_fraction','relative_hour','identity_missing_count']
    context = pd.DataFrame({'transaction_id':frame.TransactionID,'step':frame.TransactionDT,
                            'type':frame.ProductCD if 'ProductCD' in frame else 'unknown','amount':frame.TransactionAmt})
    payload = frame[['_card','_peer','TransactionDT']].copy() if family in GNN else None
    x = frame[names].copy()
    from legacy.train_ieee_cis import CATEGORICAL
    for col in CATEGORICAL.intersection(x.columns):
        x[col] = x[col].astype('string')
    return x,frame.isFraud.to_numpy(),masks,context,payload,{'balance_included':False,'protocol':'strict-prior proxy history; timestamp boundaries at 70/85 percent; no verified customer IDs','graph_shared_nodes':False}


def _elliptic(dataset,family,root):
    from legacy.train_elliptic import load_data
    frame,edges = load_data(root/'datasets/eliptic')
    t = frame.step.to_numpy()
    known = frame['class'].isin(['1','2']).to_numpy()
    ranges = ((1,28),(29,34),(35,42)) if dataset=='elliptic_pre' else ((1,34),(35,42),(43,49))
    full_masks = {s:(t>=a)&(t<=b) for s,(a,b) in zip(SPLITS,ranges)}
    masks = {s:m&known for s,m in full_masks.items()}
    names = [f'feature_{i}' for i in range(1,166 if family=='lightgbm_extended' else 94)]
    x = frame[names].astype('float32').copy()
    if family=='behavioral_xgboost':
        # Offline neighborhood attributes, not account history or propagated labels.
        from scipy.sparse import coo_matrix
        src,dst = edges
        adjacency = coo_matrix((np.ones(2*len(src)),(np.r_[src,dst],np.r_[dst,src])),shape=(len(frame),len(frame))).tocsr()
        means = adjacency@x.to_numpy()/np.maximum(np.asarray(adjacency.sum(axis=1)),1)
        x = pd.concat([x,pd.DataFrame(means,columns=['neighbor_mean_'+c for c in names])],axis=1)
    if family in ('graph_xgboost','lightgbm_extended'):
        x['snapshot_in_degree'] = np.bincount(edges[1],minlength=len(frame))
        x['snapshot_out_degree'] = np.bincount(edges[0],minlength=len(frame))
    context = pd.DataFrame({'transaction_id':frame.txId,'step':frame.step,'type':'unknown','amount':np.nan})
    payload = {'edges':edges,'known':known,'masks':full_masks} if family in GNN else None
    return x,frame['class'].eq('1').to_numpy(dtype='uint8'),masks,context,payload,{'balance_included':False,'protocol':'offline same-step snapshots; unknown labels never used as legitimate targets','adaptation':'neighborhood means replace account history' if family=='behavioral_xgboost' else '93 local fields; extended uses 165 anonymous fields'}


def load(dataset,family,root=ROOT):
    root = Path(root)
    if dataset in ('paysim','paysim_no_balance'):
        result = _paysim(dataset,family,root)
    elif dataset=='ieee_cis':
        result = _ieee(family,root)
    elif dataset in ('elliptic','elliptic_pre'):
        result = _elliptic(dataset,family,root)
    else:
        raise ValueError('Bilinmeyen veri kümesi.')
    x,y,masks,context,payload,metadata = result
    times = pd.to_numeric(context.step,errors='raise').to_numpy()
    if not np.isfinite(times).all() or (times<0).any():
        raise ValueError('Zaman alanları sonlu ve negatif olmayan değerler olmalı.')
    if not np.isin(y,[0,1]).all() or any(np.unique(y[m]).size!=2 for m in masks.values()):
        raise ValueError('Her bölmede iki geçerli sınıf bulunmalı.')
    if not (times[masks['train']].max()<times[masks['validation']].min() and times[masks['validation']].max()<times[masks['test']].min()):
        raise ValueError('Eğitim, doğrulama ve test zamanları çakışıyor.')
    if dataset=='paysim_no_balance' and any('balance' in c.lower() for c in x):
        raise AssertionError('Bakiye hariç adaptöre bakiye sızdı.')
    return result
