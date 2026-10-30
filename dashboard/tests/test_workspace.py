"""Shared catalog, dataset isolation and persistent queue regression checks."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE),str(BASE/'ml')]
import server
from catalog import ALIASES, DATASETS, MODELS, normalize_record
from dataset_docs import documentation
from dataset_adapters import load
from fixtures import make_sources


class WorkspaceTest(unittest.TestCase):
    def test_every_old_model_has_a_named_common_family(self):
        self.assertEqual(len(MODELS),13)
        for key in server.LEGACY_MODELS:
            self.assertIn(ALIASES.get(key,key),MODELS,key)
        for dataset in DATASETS:
            for model in MODELS:
                self.assertEqual(server.validate(dict(model=model,dataset=dataset))[0],model)
        with self.assertRaises(ValueError):
            server.validate(dict(model='forest',dataset='paysim',parameters={'threshold':.5}))

    def test_history_is_normalized_without_rewriting_the_record(self):
        original=dict(id='old',model='no_balance',model_name='No-balance',dataset='paysim',metrics={'f1_score':.2})
        result=normalize_record(original)
        self.assertEqual((result['model'],result['dataset']),('xgboost','paysim_no_balance'))
        self.assertEqual(original['model'],'no_balance')
        self.assertEqual(result['metrics'],original['metrics'])
        self.assertEqual(result['artifact_model'],'no_balance')

    def test_paysim_variants_have_identical_rows_and_no_balance_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);make_sources(root)
            for model in ('xgboost','behavioral_xgboost','graph_xgboost','lightgbm_extended','graphsage'):
                a=load('paysim',model,root)
                b=load('paysim_no_balance',model,root)
                self.assertTrue((a[1]==b[1]).all())
                self.assertTrue(a[3].equals(b[3]))
                self.assertTrue(any('balance' in c.lower() for c in a[0]))
                self.assertFalse(any('balance' in c.lower() for c in b[0]))
                for s in a[2]:
                    self.assertTrue((a[2][s]==b[2][s]).all())

    def test_dictionaries_cover_all_source_columns(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);make_sources(root)
            for dataset in DATASETS:
                docs=documentation(root,dataset)
                self.assertEqual(len(docs['models']),13)
                self.assertTrue(all(f['description'] and f['role'] for f in docs['fields']))
                if dataset.startswith('elliptic'):
                    self.assertEqual(len([f for f in docs['fields'] if f['name'].startswith('feature_')]),165)
                if dataset=='paysim_no_balance':
                    self.assertTrue(all(f['role']=='dışlanan' for f in docs['fields'] if f['group']=='Bakiye'))

    def test_batch_builds_both_axes_and_reports_individual_failures(self):
        def start(payload):
            self.assertEqual(server.MAX_PARALLEL,1)
            if payload['model']=='catboost':
                raise ValueError('missing test runtime')
            return dict(id=payload['model']+'-'+payload['dataset'],**payload)
        with tempfile.TemporaryDirectory() as temp, patch.object(server,'ROOT',Path(temp)),patch.object(server,'start_job',side_effect=start):
            a=server.start_batch(dict(model='xgboost',dataset='paysim',scope='model_all_datasets',parameters={'rounds':5}))
            self.assertEqual(len(a['runs']),5)
            self.assertTrue(all(r['parameters']=={'rounds':5} for r in a['runs']))
            b=server.start_batch(dict(model='forest',dataset='ieee_cis',scope='dataset_all_models',parameters={'max_depth':30}))
            self.assertEqual(len(b['runs']),12)
            self.assertEqual(len(b['errors']),1)
            self.assertTrue(all(r['parameters']=={} for r in b['runs'] if r['model']!='forest'))
            self.assertEqual(next(r for r in b['runs'] if r['model']=='forest')['parameters'],{'max_depth':30})

    def test_queue_survives_a_new_server_and_does_not_launch_twice(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for i in (1,2):
                directory=root/f'20261031T000000-{i:08x}';directory.mkdir()
                record=dict(id=directory.name,model='xgboost',dataset='paysim',catalog_version=2,status='queued',
                            created_at=f'2026-10-31T00:00:0{i}+00:00',python=sys.executable)
                (directory/'run.json').write_text(json.dumps(record),encoding='utf-8')
            process=MagicMock();process.poll.return_value=None
            with patch.object(server,'RUNS',root),patch.object(server,'PROCESSES',{}),patch.object(server,'MAX_PARALLEL',2),\
                 patch.object(server.subprocess,'Popen',return_value=process) as launch,patch.object(server.threading,'Thread'):
                server.queue_tick();server.queue_tick()
                self.assertEqual(launch.call_count,2)
                self.assertEqual(len(server.PROCESSES),2)
                self.assertTrue(all((root/k/'run.json').is_file() for k in server.PROCESSES))


if __name__=='__main__':
    unittest.main()
