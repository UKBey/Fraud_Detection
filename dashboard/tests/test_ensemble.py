import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE),str(BASE/'ml')]
import numpy as np
import pandas as pd
import ensemble
import ensemble_service
import server
from prediction_artifacts import export_predictions


class EnsembleTest(unittest.TestCase):
    def sources(self,root,n=4):
        ids=[]
        for j in range(n):
            rid=f'20261031T000000-{j:08x}';ids.append(rid)
            directory=root/'output/runs'/rid;out=directory/'artifacts';out.mkdir(parents=True)
            record=dict(id=rid,model=f'model{j}',model_name=f'Model {j}',dataset='paysim',status='completed',catalog_version=2,metrics={'decision_threshold':.5})
            (directory/'run.json').write_text(json.dumps(record))
            for split,steps in [('validation',range(1,9)),('test',range(9,11))]:
                times=np.repeat(list(steps),8);y=np.tile([0,1,0,0,1,0,0,1],len(steps))
                p=np.where(y==1,.85,.15) if j==0 else np.where(y==1,.2,.8) if j==1 else np.full(len(y),.1)
                export_predictions(out,pd.DataFrame({'step':times}),y,p,split)
        return dict(dataset='paysim',depends_on=ids,parameters=dict(methods=['hard','soft','stacking'],min_size=1,max_size=n))

    def test_all_three_methods_exclude_singletons_and_freeze_top_ten(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);job=self.sources(root);out=root/'result/artifacts'
            original=ensemble.matrix;reads=[]
            def checked(dirs,split):
                if split=='test':
                    frozen=json.loads((out/'finalists.json').read_text())
                    self.assertEqual(len(frozen),10)
                    self.assertTrue(all(not any(k.startswith('test_') for k in r) for r in frozen))
                    reference=json.loads((out/'baseline.json').read_text())
                    self.assertEqual(reference['model'],'model0')
                    self.assertNotIn('test_f1_score',reference)
                reads.append(split);return original(dirs,split)
            with patch.object(ensemble,'matrix',side_effect=checked):
                ensemble.run(out,job,root,prepare=False)
            self.assertEqual(reads,['validation','test'])
            with (out/'results.csv').open() as stream:rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),33)
            self.assertEqual({r['method'] for r in rows},{'hard','soft','stacking'})
            self.assertEqual(sum(bool(r['test_f1_score']) for r in rows),10)
            self.assertEqual(sum(r['size']=='1' for r in rows),0)
            self.assertEqual(json.loads((out/'config.json').read_text())['parameters']['min_size'],2)
            baseline=json.loads((out/'baseline.json').read_text())
            self.assertEqual(baseline['test_f1_score'],1.)
            page=ensemble_service.results(out.parent,{'method':['hard'],'size':['2'],'page':['2'],'page_size':['10']})
            self.assertEqual(page['baseline'],baseline)
            self.assertEqual(page['total'],7)
            self.assertEqual(page['candidate_total'],6)
            hard=next(r for r in rows if r['id']=='hard:0,1')
            self.assertEqual(int(hard['validation_true_positives']),0)
            self.assertEqual(int(hard['validation_false_positives']),0)
            frozen=[(r['id'],r['threshold'],r['validation_pr_auc_average_precision']) for r in json.loads((out/'finalists.json').read_text())]
            for rid in job['depends_on']:
                p=root/'output/runs'/rid/'artifacts/test_predictions.csv'
                frame=pd.read_csv(p,float_precision='round_trip');frame['label']=1-frame.label;frame.to_csv(p,index=False,float_format='%.17g')
            ensemble.run(root/'changed_test',job,root,prepare=False)
            changed=[(r['id'],r['threshold'],r['validation_pr_auc_average_precision']) for r in json.loads((root/'changed_test/finalists.json').read_text())]
            self.assertEqual(frozen,changed)
            changed_reference=json.loads((root/'changed_test/baseline.json').read_text())
            self.assertEqual(changed_reference['run_id'],baseline['run_id'])
            self.assertEqual(changed_reference['validation_pr_auc_average_precision'],baseline['validation_pr_auc_average_precision'])

    def test_alignment_is_by_identity_and_rejects_inconsistent_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);job=self.sources(root);dirs=[root/'output/runs'/rid for rid in job['depends_on']]
            path=dirs[1]/'artifacts/validation_predictions.csv'
            frame=pd.read_csv(path,float_precision='round_trip').iloc[::-1];frame.to_csv(path,index=False,float_format='%.17g')
            _,x=ensemble.matrix(dirs,'validation');self.assertEqual(x.shape,(64,4))
            frame.loc[frame.index[0],'label']=1-int(frame.iloc[0].label);frame.to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,'labels'):ensemble.matrix(dirs,'validation')

    def test_reference_sorts_and_paginates_with_results_without_changing_saved_ranks(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);out=directory/'artifacts';out.mkdir()
            rows=[dict(rank=i+1,id=f'hard:{i}',method='hard',size=2,validation_pr_auc_average_precision=.95-i*.025,validation_f1_score=.2+i*.03) for i in range(20)]
            path=out/'results.csv'
            with path.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            before=path.read_bytes()
            baseline=dict(id='base:best',method='base',size=1,validation_pr_auc_average_precision=.61,validation_f1_score=.68)
            (out/'baseline.json').write_text(json.dumps(baseline))
            pages=[ensemble_service.results(directory,{'page':[str(page)],'page_size':['10']}) for page in (1,2,3)]
            self.assertEqual(pages[0]['total'],21);self.assertEqual(pages[0]['candidate_total'],20)
            self.assertFalse(any(r.get('is_reference') for r in pages[0]['items']))
            combined=[r for page in pages for r in page['items']]
            self.assertEqual(len(combined),21)
            self.assertEqual([r['rank'] for r in combined],list(range(1,22)))
            self.assertEqual([r['rank'] for r in combined if r.get('is_reference')],[15])
            f1=ensemble_service.results(directory,{'sort':['validation_f1_score'],'direction':['desc'],'page_size':['25']})
            self.assertEqual([float(r['validation_f1_score']) for r in f1['items']],sorted([float(r['validation_f1_score']) for r in combined],reverse=True))
            ascending=ensemble_service.results(directory,{'sort':['validation_pr_auc_average_precision'],'direction':['asc'],'page_size':['25']})
            self.assertEqual(ascending['items'][6]['id'],'base:best')
            self.assertEqual(before,path.read_bytes())

    def test_requested_minimum_three_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);job=self.sources(root);job['parameters']['min_size']=3
            out=root/'result';ensemble.run(out,job,root,prepare=False)
            with (out/'results.csv').open() as stream:rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),15)
            self.assertEqual({int(r['size']) for r in rows},{3,4})
            self.assertEqual(json.loads((out/'config.json').read_text())['parameters']['min_size'],3)

    def test_chronological_partitions_keep_whole_timestamps(self):
        frame=pd.DataFrame({'step':np.repeat(range(8),4),'label':np.tile([0,1,0,1],8)})
        parts=ensemble.chronological_parts(frame)
        self.assertTrue((sum(parts.values())==1).all())
        self.assertLess(frame.step[parts['meta_fit']].max(),frame.step[parts['threshold']].min())
        self.assertLess(frame.step[parts['threshold']].max(),frame.step[parts['ranking']].min())
        frame['label']=0
        with self.assertRaisesRegex(ValueError,'both classes'):ensemble.chronological_parts(frame)

    def test_ieee_risk_ids_are_saved_and_legacy_caches_are_verified_before_repair(self):
        from fixtures import make_sources
        from training import train
        from replay_predictions import recover
        from dataset_adapters import load
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);make_sources(root)
            directory=root/'output/runs/risk';out=directory/'artifacts'
            metrics=json.loads(train(out,'ieee_cis','risk_rules',{},root).read_text())
            record=dict(id='risk',model='risk_rules',dataset='ieee_cis',status='completed',catalog_version=2,python=sys.executable,metrics=metrics)
            (directory/'run.json').write_text(json.dumps(record))
            frozen={name:(out/name).read_bytes() for name in ('risk_model.json','test_metrics.json','config.json')}
            _,labels,masks,context,_,_=load('ieee_cis','xgboost',root)
            other=root/'output/runs/other/artifacts';other.mkdir(parents=True)
            originals={}
            for split in ('validation','test'):
                frame=pd.read_csv(out/f'{split}_predictions.csv',float_precision='round_trip')
                self.assertEqual(frame.transaction_id.tolist(),context.loc[masks[split],'transaction_id'].tolist())
                self.assertEqual(frame.sample_id.astype(str).tolist(),frame.transaction_id.astype(str).tolist())
                originals[split]=frame.probability.to_numpy().copy()
                frame=frame.drop(columns=['transaction_id','sample_id'])
                if split=='validation':frame['sample_id']=[f'validation:{i}' for i in range(len(frame))]
                frame.to_csv(out/f'{split}_predictions.csv',index=False,float_format='%.17g')
                export_predictions(other,context.loc[masks[split]],labels[masks[split]],np.zeros(masks[split].sum()),split)
            with patch.object(ensemble.subprocess,'run',side_effect=lambda *a,**k:recover(directory,root)), \
                 patch('rules.risk_algorithm.fit_supervised',side_effect=AssertionError('Must not fit during repair')):
                ensemble.prepare_validation(directory,root)
            for split in ('validation','test'):
                frame,x=ensemble.matrix([directory,other.parent],split)
                self.assertEqual(x.shape,(int(masks[split].sum()),2))
                actual=pd.read_csv(out/f'{split}_predictions.csv',float_precision='round_trip')
                self.assertTrue(np.array_equal(actual.probability,originals[split]))
            self.assertEqual(frozen,{name:(out/name).read_bytes() for name in frozen})
            path=out/'test_predictions.csv'
            corrupt=pd.read_csv(path,float_precision='round_trip').drop(columns=['transaction_id','sample_id'])
            corrupt.loc[0,'amount']+=1
            corrupt.to_csv(path,index=False,float_format='%.17g');before=path.read_bytes()
            with self.assertRaisesRegex(ValueError,'context differs'):recover(directory,root)
            self.assertEqual(before,path.read_bytes())

    def test_progress_retries_temporary_windows_file_locks(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'progress.json'
            original=Path.replace;attempts=[]
            def intermittent(source,target):
                attempts.append(str(source))
                if len(attempts)==1:raise PermissionError('Temporary file lock')
                return original(source,target)
            with patch.object(Path,'replace',intermittent),patch('prediction_artifacts.time.sleep'):
                ensemble.save(path,{'done':25})
            self.assertEqual(len(attempts),2);self.assertEqual(json.loads(path.read_text()),{'done':25})

    def test_requests_freeze_all_model_groups_and_pending_dependencies(self):
        models=list(server.CATALOG)
        runs=[dict(id=f'id{i}',model=m,dataset='paysim',catalog_version=2,status='queued',created_at='2026-10-31') for i,m in enumerate(models)]
        plans,errors=ensemble_service.validate(dict(dataset='paysim'),runs)
        self.assertFalse(errors);self.assertEqual(len(plans[0]['depends_on']),13)
        self.assertEqual(plans[0]['parameters']['min_size'],2);self.assertEqual(plans[0]['parameters']['max_size'],13)
        _,errors=ensemble_service.validate(dict(dataset='all'),runs);self.assertEqual(len(errors),4)
        with self.assertRaises(ValueError):ensemble_service.validate(dict(dataset='paysim',methods=['invalid']),runs)
        with self.assertRaises(ValueError):ensemble_service.validate(dict(dataset='paysim',min_size=0),runs)
        with self.assertRaises(ValueError):ensemble_service.validate(dict(dataset='paysim',min_size=1),runs)
        plans,_=ensemble_service.validate(dict(dataset='paysim',min_size=3,max_size=5),runs)
        self.assertEqual(plans[0]['parameters']['min_size'],3)
        with self.assertRaises(ValueError):ensemble_service.validate(dict(dataset='paysim',min_size=4,max_size=3),runs)
        with self.assertRaises(ValueError):ensemble_service.validate(dict(dataset='paysim',models=[models[0]]),runs)

    def test_queue_waits_for_base_models_and_fails_on_cancelled_dependency(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);base=root/'20261031T000000-00000001';scan=root/'20261031T000001-00000002'
            base.mkdir();scan.mkdir()
            original=dict(id=base.name,model='xgboost',dataset='paysim',status='queued',catalog_version=2,created_at='2026-10-31',python=sys.executable)
            combined=dict(id=scan.name,model='ensemble',kind='ensemble',dataset='paysim',status='queued',catalog_version=2,created_at='2026-10-31',python=sys.executable,depends_on=[base.name])
            (base/'run.json').write_text(json.dumps(original));(scan/'run.json').write_text(json.dumps(combined))
            process=MagicMock();process.poll.return_value=None
            with patch.object(server,'RUNS',root),patch.object(server,'PROCESSES',{}),patch.object(server,'MAX_PARALLEL',2),patch.object(server.subprocess,'Popen',return_value=process) as start,patch.object(server.threading,'Thread'):
                server.queue_tick();self.assertEqual(start.call_count,1)
                self.assertNotIn(scan.name,server.PROCESSES)
                original['status']='cancelled';(base/'run.json').write_text(json.dumps(original))
                server.queue_tick();self.assertEqual(json.loads((scan/'run.json').read_text())['status'],'failed')


if __name__=='__main__':unittest.main()
