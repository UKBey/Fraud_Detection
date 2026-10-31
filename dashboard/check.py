"""Run repository checks with the interpreters required by each backend."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    sys.path.insert(0,str(BASE))
    from server import model_python
    environment=dict(os.environ,PYTHONPATH=os.pathsep.join([str(BASE),str(BASE/'ml')]),PYTHONIOENCODING='utf-8')
    def run(cmd):
        print('CHECK: '+' '.join(map(str,cmd)),flush=True)
        subprocess.run(list(map(str,cmd)),cwd=ROOT,env=environment,check=True)
    run([model_python('xgboost'),'-m','unittest','discover','-s','dashboard/tests','-p','test_*.py'])
    run([model_python('graphsage'),'-m','unittest','discover','-s','dashboard/tests','-p','test_gnn_runtime.py'])
    for path in sorted((BASE/'tests').glob('*.js'))+sorted((BASE/'tests').glob('*.mjs')):
        run(['node',path])
    run(['node','--check',BASE/'web/app.js'])
    if args.smoke:
        # A fresh fixture directory is independent of real datasets and prior caches.
        import tempfile
        with tempfile.TemporaryDirectory(prefix='fraud-smoke-') as temp:
            run([model_python('xgboost'),BASE/'tests/fixtures.py',temp])
            for group,model in [('standard','xgboost'),('boosting','lightgbm'),('gnn','graphsage')]:
                run([model_python(model),BASE/'tests/smoke_models.py','--root',temp,'--group',group,'--replay'])
            run([model_python('xgboost'),BASE/'tests/integration_ensemble.py','--root',temp])
    print('All requested checks passed.',flush=True)


if __name__=='__main__':
    main()
