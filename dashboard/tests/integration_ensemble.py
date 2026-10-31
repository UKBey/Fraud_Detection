"""Exercise the real HTTP queue and worker against isolated smoke checkpoints."""
import argparse
import json
import shutil
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request,urlopen
from urllib.error import HTTPError

BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE),str(BASE/'ml')]
import server


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);args=parser.parse_args()
    root=args.root.resolve()
    for di,dataset in enumerate(server.DATASETS):
        for mi,source in enumerate(sorted((root/'smoke_results'/dataset).iterdir())):
            record=json.loads((source/'run.json').read_text(encoding='utf-8'))
            rid=f'20261031T010000-{di*100+mi:08x}';directory=root/'output/runs'/rid
            if not directory.exists():shutil.copytree(source,directory)
            record.update(id=rid,created_at='2026-10-31T01:00:00+00:00')
            (directory/'run.json').write_text(json.dumps(record),encoding='utf-8')
    shutil.copytree(BASE,root/'dashboard',ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
    with patch.object(server,'ROOT',root),patch.object(server,'RUNS',root/'output/runs'),patch.object(server,'PROCESSES',{}),patch.object(server,'MAX_PARALLEL',1),patch.object(server,'ensure_queue'):
        http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
        thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{http.server_port}'
        try:
            session=json.load(urlopen(base+'/api/session'))
            def post(path,payload,token=None):
                return json.load(urlopen(Request(base+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Origin':base,'X-Dashboard-Token':token or session['token']})))
            payload=dict(dataset='paysim',models=['xgboost','forest','logistic'],methods=['hard','soft','stacking'],min_size=3,max_size=3)
            try:post('/api/ensembles',payload,'invalid');raise AssertionError('CSRF protection failed')
            except HTTPError as error:assert error.code==403
            created=post('/api/ensembles',payload);assert not created['errors']
            job=created['runs'][0]
            assert len(json.load(urlopen(base+'/api/ensembles'))['runs'])>=1
            assert all(r.get('kind')!='ensemble' for r in json.load(urlopen(base+'/api/runs'))['runs'])
            server.queue_tick()
            path=root/'output/runs'/job['id'];deadline=time.monotonic()+90
            while time.monotonic()<deadline:
                record=json.loads((path/'run.json').read_text(encoding='utf-8'))
                if record['status'] not in ('running','queued'):break
                time.sleep(.1)
            assert record['status']=='completed',(record,(path/'run.log').read_text(encoding='utf-8'))
            data=json.load(urlopen(base+'/api/ensemble-results?id='+job['id']))
            assert data['total']==4 and data['candidate_total']==3 and len(data['finalists'])==3
            assert data['baseline']['run_id'] in job['depends_on'] and data['baseline']['size']==1
            filtered=json.load(urlopen(base+'/api/ensemble-results?id='+job['id']+'&method=stacking&size=3'))
            assert filtered['total']==2 and filtered['candidate_total']==1
            assert filtered['baseline']==data['baseline']
            extra=post('/api/ensembles',payload)['runs'][0]
            assert post('/api/cancel',{'id':extra['id']})['status']=='cancelled'
            assert b'ensemble-form' in urlopen(base+'/').read()
            assert b'loadEnsembles' in urlopen(base+'/ensemble.js').read()
            print('Ensemble HTTP authentication, queue worker, result filters and cancellation PASSED',flush=True)
        finally:http.shutdown();http.server_close();thread.join()


if __name__=='__main__':main()
