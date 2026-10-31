"""HTTP-facing ensemble request validation and paged result access; no ML imports."""
import csv
import json
from collections import OrderedDict
from pathlib import Path
import threading
from catalog import DATASETS, MODELS

RESULT_CACHE = OrderedDict()
CACHE_LOCK = threading.Lock()


def candidates(runs,dataset):
    selected = {}
    eligible = sorted((r for r in runs if r.get('catalog_version')==2 and r.get('dataset')==dataset and r.get('model') in MODELS
                       and r['status'] in ('completed','running','queued')),key=lambda r:r.get('created_at',''),reverse=True)
    for run in eligible:
        selected.setdefault(run['model'],run)
    return [dict(model=k,name=v['name'],run=selected.get(k)) for k,v in MODELS.items()]


def validate(payload,runs):
    if not isinstance(payload,dict):raise ValueError('Geçersiz birleşim isteği.')
    dataset = payload.get('dataset')
    models = payload.get('models',list(MODELS))
    methods = payload.get('methods',['hard','soft','stacking'])
    if dataset not in DATASETS and dataset!='all':raise ValueError('Geçersiz veri seçeneği.')
    if not isinstance(models,list) or not 2<=len(models)<=13 or len(models)!=len(set(models)) or any(m not in MODELS for m in models):
        raise ValueError('2–13 farklı katalog modeli seçin.')
    if not isinstance(methods,list) or not methods or len(methods)!=len(set(methods)) or any(m not in ('hard','soft','stacking') for m in methods):
        raise ValueError('Hard, soft veya stacking yöntemlerinden en az birini seçin.')
    lo,hi = payload.get('min_size',2),payload.get('max_size',len(models))
    if any(isinstance(n,bool) or not isinstance(n,int) for n in (lo,hi)) or not 2<=lo<=hi<=len(models):
        raise ValueError('Grup boyutları 2 ile seçilen model sayısı arasında olmalı; minimum maksimumu aşamaz.')
    plans,errors = [],[]
    for d in DATASETS if dataset=='all' else [dataset]:
        current = {c['model']:c['run'] for c in candidates(runs,d)}
        missing = [MODELS[m]['name'] for m in models if not current[m]]
        if missing:
            errors.append(dict(dataset=d,error='Çalışması bulunmayan modeller: '+', '.join(missing)));continue
        plans.append(dict(dataset=d,depends_on=[current[m]['id'] for m in models],
                          parameters=dict(methods=methods,min_size=lo,max_size=hi,finalists=10,ranking='pr_auc_then_f1')))
    return plans,errors


def results(directory,query):
    directory = Path(directory);out = directory/'artifacts'
    progress_path = out/'progress.json'
    data = dict(progress=json.loads(progress_path.read_text()) if progress_path.is_file() else None,items=[],total=0,pages=1,page=1,finalists=[])
    for key,name in [('protocol','config.json'),('finalists','finalists.json'),('baseline','baseline.json')]:
        path = out/name
        if path.is_file():data[key] = json.loads(path.read_text(encoding='utf-8'))
    path = out/'results.csv'
    if not path.is_file():return data
    stamp = (path.stat().st_mtime_ns,path.stat().st_size)
    key = str(path.resolve())
    with CACHE_LOCK:
        if key not in RESULT_CACHE or RESULT_CACHE[key][0]!=stamp:
            with path.open(encoding='utf-8',newline='') as stream:rows = list(csv.DictReader(stream))
            RESULT_CACHE[key] = (stamp,rows)
            while len(RESULT_CACHE)>2:RESULT_CACHE.popitem(last=False)
        RESULT_CACHE.move_to_end(key);rows = RESULT_CACHE[key][1]
    method = query.get('method',['all'])[0];size = query.get('size',['all'])[0]
    if method not in ('all','hard','soft','stacking'):raise ValueError('Geçersiz yöntem filtresi.')
    if size!='all' and size not in [str(n) for n in range(2,14)]:raise ValueError('Geçersiz grup boyutu.')
    rows = [dict(r) for r in rows if int(r['size'])>=2]
    if data.get('baseline'):rows.append(dict(data['baseline'],is_reference=True))
    rows.sort(key=lambda r:(-float(r['validation_pr_auc_average_precision']),-float(r['validation_f1_score']),int(r['size']),r['id']))
    for rank,row in enumerate(rows,1):row['rank']=rank
    rows = [r for r in rows if r.get('is_reference') or ((method=='all' or r['method']==method) and (size=='all' or str(r['size'])==size))]
    sort = query.get('sort',['rank'])[0];direction = query.get('direction',['asc'])[0]
    if sort not in ('rank','validation_f1_score','validation_pr_auc_average_precision') or direction not in ('asc','desc'):
        raise ValueError('Geçersiz sıralama.')
    rows.sort(key=lambda r:(-float(r[sort]) if direction=='desc' else float(r[sort]),r['rank']))
    page = max(1,int(query.get('page',['1'])[0]));page_size = int(query.get('page_size',['25'])[0])
    if page_size not in (10,25,50):raise ValueError('Sayfa boyutu 10, 25 veya 50 olmalı.')
    pages = max(1,(len(rows)+page_size-1)//page_size);page = min(page,pages)
    data.update(items=rows[(page-1)*page_size:page*page_size],total=len(rows),candidate_total=sum(not r.get('is_reference',False) for r in rows),pages=pages,page=page)
    return data
