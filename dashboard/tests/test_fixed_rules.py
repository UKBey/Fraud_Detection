"""Checks for fixed policy, label isolation, adapter provenance and evaluation."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from rules.fixed_rule_model import predict, policy, THRESHOLD
from rules.fixed_rule_adapters import load_features, DATASETS
from rules.run_fixed_rules import run, _evaluation_labels


class FixedRulesTest(unittest.TestCase):
    def test_fixed_decisions_are_row_independent_and_explained(self):
        frame = pd.DataFrame({"amount": [200., 100., 20.], "sender_balance_before": [100., 100., 100.],
                              "sender_balance_after": [0., 0., 80.], "is_debit": [1, 1, 1], "is_cash_movement": [1, 1, 1]})
        output = predict(frame)
        self.assertEqual(output.predicted_fraud.tolist(), [0, 1, 0])
        self.assertEqual(output.rules_fired.tolist(), ["sender_overspend;sender_balance_mismatch", "full_balance_exit", ""])
        pd.testing.assert_frame_equal(output.iloc[:1], predict(frame.iloc[:1]))
        extra = pd.concat([frame, pd.DataFrame({"amount": [1e12], "sender_balance_before": [1.], "is_debit": [1]})], ignore_index=True)
        pd.testing.assert_frame_equal(output, predict(extra).iloc[:3])
        self.assertEqual(THRESHOLD, .6)
        self.assertFalse(policy()['training_performed'])

    def test_missing_information_and_input_validation(self):
        empty = predict(pd.DataFrame(index=range(2)))
        self.assertEqual(empty.assessment.tolist(), ["insufficient_evidence"] * 2)
        self.assertEqual(empty.predicted_fraud.tolist(), [0, 0])
        for features in ({"label": [1]}, {"isFraud": [0]}, {"class": ["unknown"]},
                         {"amount": [-1]}, {"amount": [np.inf]}, {"is_debit": [2]}):
            with self.subTest(features=features), self.assertRaises(ValueError):
                predict(pd.DataFrame(features))
        graph = predict(pd.DataFrame({"incoming_links": [25, 1], "outgoing_links": [25, 1],
                                      "chain_peer_fraction": [0, 1], "chain_depth": [0, 3]}))
        self.assertEqual(graph.predicted_fraud.tolist(), [0, 0])
        self.assertGreater(graph.risk_score.iloc[1], graph.risk_score.iloc[0])
        self.assertEqual(graph.assessment.tolist(), ['limited_graph_evidence']*2)

    def test_overlapping_velocity_rules_do_not_stack(self):
        result = predict(pd.DataFrame({"events_last_hour": [12], "events_last_day": [50], "seconds_since_previous": [0]}))
        self.assertAlmostEqual(result.risk_score.iloc[0], .45)
        self.assertEqual(result.predicted_fraud.iloc[0], 0)
        sweep = predict(pd.DataFrame({"amount": [100, 99, 100], "sender_balance_before": [100]*3,
                                      "sender_balance_after": [0, 1, 0], "is_cash_movement": [1, 1, 0]}))
        self.assertEqual(sweep.predicted_fraud.tolist(), [1, 0, 0])

    def make_sources(self, root):
        (root / 'output/data/paysim/splits').mkdir(parents=True)
        paysim = pd.DataFrame({"step": [632, 633, 634, 635], "type": ["TRANSFER"]*4,
                              "amount": [200, 100, 20, 10], "oldbalanceOrg": [100]*4,
                              "newbalanceOrig": [0, 0, 80, 90]})
        paysim.to_csv(root/'output/data/paysim/splits/test.csv', index=False)
        (root/'datasets/paysim').mkdir(parents=True)
        paysim.to_csv(root/'datasets/paysim/fraud_data.csv', index=False)
        ieee = root/'datasets/ieee_cis'; ieee.mkdir(parents=True)
        pd.DataFrame({"TransactionID": range(60), "TransactionDT": np.arange(60)*30,
                      "TransactionAmt": [10, 1000]*30, "card1": [1]*60}).to_csv(ieee/'train_transaction.csv', index=False)
        elliptic = root/'datasets/eliptic'; elliptic.mkdir(parents=True)
        with (elliptic/'elliptic_txs_features.csv').open('w', newline='') as stream, (elliptic/'elliptic_txs_edgelist.csv').open('w', newline='') as edges:
            fw, ew = csv.writer(stream), csv.writer(edges)
            ew.writerow(['txId1', 'txId2'])
            for step in range(1, 50):
                for j in range(26):
                    tx = step*1000+j
                    fw.writerow([tx, step]+[j]*165)
                    if j:
                        ew.writerow([step*1000, tx]); ew.writerow([tx, step*1000])

    def add_labels(self, root, flip=False):
        for path in [root/'output/data/paysim/splits/test.csv', root/'datasets/paysim/fraud_data.csv', root/'datasets/ieee_cis/train_transaction.csv']:
            frame = pd.read_csv(path)
            frame['isFraud'] = (np.arange(len(frame)) % 2) ^ int(flip)
            frame.to_csv(path, index=False)
        classes = [{"txId": s*1000+j, "class": 'unknown' if j==25 else ('1' if (j%2)^int(flip) else '2')}
                   for s in range(1, 50) for j in range(26)]
        pd.DataFrame(classes).to_csv(root/'datasets/eliptic/elliptic_txs_classes.csv', index=False)

    def test_all_datasets_work_without_labels_and_do_not_read_them(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.make_sources(root)
            saved = {}
            real_read = pd.read_csv
            def guarded_read(path, *args, **kwargs):
                self.assertNotIn('classes', str(path))
                if kwargs.get('nrows') != 0:
                    self.assertIsNotNone(kwargs.get('usecols'))
                    self.assertFalse({'isFraud', 'label', 'class'}.intersection(kwargs['usecols']))
                return real_read(path, *args, **kwargs)
            with patch('rules.fixed_rule_adapters.pd.read_csv', side_effect=guarded_read), patch('rules.run_fixed_rules._evaluation_labels', side_effect=AssertionError('labels must not be accessed')):
                for dataset in DATASETS:
                    out = root/dataset
                    run(out, dataset, root)
                    saved[dataset] = (out/'predictions.csv').read_bytes()
                    self.assertNotIn('label', real_read(out/'predictions.csv').columns)
                    self.assertEqual(json.loads((out/'rules.fixed_rule_model.json').read_text()), policy())
            self.add_labels(root, flip=True)
            for dataset in DATASETS:
                out = root/(dataset+'_changed')
                run(out, dataset, root)
                self.assertEqual(saved[dataset], (out/'predictions.csv').read_bytes())

    def test_evaluation_runs_after_prediction_and_reconciles(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.make_sources(root); self.add_labels(root)
            for dataset in DATASETS:
                out = root/dataset
                def checked_labels(*args):
                    self.assertTrue((out/'predictions.csv').exists())
                    return _evaluation_labels(*args)
                with patch('rules.run_fixed_rules._evaluation_labels', side_effect=checked_labels):
                    path = run(out, dataset, root, evaluate=True)
                m = json.loads(path.read_text())
                self.assertEqual(m['threshold_source'], 'fixed_policy')
                self.assertFalse(m['training_performed'])
                self.assertNotIn('frozen_validation_threshold', m)
                frame = pd.read_csv(out/'test_predictions.csv')
                self.assertEqual(int(((frame.label==1) & (frame.probability>=THRESHOLD)).sum()), m['true_positives'])
                if dataset.startswith('elliptic'):
                    self.assertEqual(m['test_rows'], (8 if dataset=='elliptic_pre' else 7)*25)
                    self.assertEqual(m['limited_graph_evidence_rows'], m['test_rows'])
                    self.assertTrue(frame.assessment.eq('limited_graph_evidence').all())
                    self.assertEqual(m['true_positives'] + m['false_positives'], 0)
                    self.assertEqual(m['false_negatives'], m['test_fraud_rows'])
                    config = json.loads((out/'fixed_config.json').read_text())
                    self.assertGreater(config['limited_graph_evidence_rows'], m['test_rows'])

    def test_ieee_history_excludes_same_timestamp_and_future_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); path=root/'datasets/ieee_cis'; path.mkdir(parents=True)
            pd.DataFrame({"TransactionID": [1, 2, 3, 4], "TransactionDT": [100, 100, 130, 200],
                          "TransactionAmt": [10, 20, 500, 1e8], "card1": [1]*4}).to_csv(path/'train_transaction.csv', index=False)
            features, _, _ = load_features('ieee_cis', root, split='all')
            self.assertTrue(features.previous_amount.iloc[:2].isna().all())
            self.assertEqual(features.previous_amount.iloc[2], 20)
            self.assertEqual(features.seconds_since_previous.iloc[2], 30)
            self.assertEqual(features.events_last_hour.tolist(), [0, 0, 2, 3])
            self.assertEqual(features.events_last_day.tolist(), [0, 0, 2, 3])
            invalid = pd.read_csv(path/'train_transaction.csv')
            invalid.loc[0, 'TransactionDT'] = np.nan
            invalid.to_csv(path/'train_transaction.csv', index=False)
            with self.assertRaises(ValueError):
                load_features('ieee_cis', root, split='test')

    def test_anonymous_numeric_fields_do_not_change_graph_motifs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.make_sources(root)
            path = root/'datasets/eliptic'
            before, _, _ = load_features('elliptic_pre', root)
            frame = pd.read_csv(path/'elliptic_txs_features.csv', header=None)
            frame.iloc[:, 2:] = 1e9
            frame.to_csv(path/'elliptic_txs_features.csv', header=False, index=False)
            after, _, _ = load_features('elliptic_pre', root)
            pd.testing.assert_frame_equal(before, after)

    def test_event_windows_isolate_entities_and_exclude_current_timestamp(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root/'datasets/ieee_cis'; path.mkdir(parents=True)
            source = pd.DataFrame({'TransactionID': range(8), 'TransactionDT': [0, 0, 30, 30, 3600, 3601, 86400, 86401],
                                   'TransactionAmt': [10]*8, 'card1': [1, 2, 1, 1, 2, 1, 1, 2]})
            source.to_csv(path/'train_transaction.csv', index=False)
            features, context, _ = load_features('ieee_cis', root, split='all')
            for i, row in context.iterrows():
                current = source.loc[source.TransactionID == row.transaction_id].iloc[0]
                for field, window in [('events_last_hour', 3600), ('events_last_day', 86400)]:
                    expected = ((source.card1 == current.card1) &
                                (source.TransactionDT >= current.TransactionDT-window) &
                                (source.TransactionDT < current.TransactionDT)).sum()
                    self.assertEqual(features.loc[i, field], expected)

    def test_identity_refines_history_without_becoming_a_learned_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root/'datasets/ieee_cis'; path.mkdir(parents=True)
            pd.DataFrame({'TransactionID':[1,2,3,4], 'TransactionDT':[0,10,20,30],
                          'TransactionAmt':[10,100,20,200], 'card1':[1]*4, 'addr2':[87]*4,
                          'P_emaildomain':['a','b','a','a']}).to_csv(path/'train_transaction.csv',index=False)
            pd.DataFrame({'TransactionID':[4,2,1,3], 'DeviceInfo':['phone2','phone1','phone1','phone1']}).to_csv(path/'train_identity.csv',index=False)
            features, _, config = load_features('ieee_cis',root,split='all')
            self.assertTrue(features.previous_amount.iloc[[0,1,3]].isna().all())
            self.assertEqual(features.previous_amount.iloc[2],10)
            self.assertNotIn('entity_age_seconds',features)
            self.assertIn('DeviceInfo',config['entity_keys'])
            self.assertFalse(config['labels_read'])

    def test_dashboard_accepts_fixed_policy_on_all_datasets(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'dashboard'))
        import server
        import dashboard_worker
        import rules.run_fixed_rules as run_fixed_rules
        for dataset in DATASETS:
            self.assertEqual(server.validate({"model": "fixed_rules", "dataset": dataset}), ('fixed_rules', {'device': 'cpu'}))
        for parameters in ({"threshold": .5}, {"rounds": 10}, {"device": 'cuda'}):
            with self.assertRaises(ValueError):
                server.validate({"model": "fixed_rules", "dataset": 'paysim', "parameters": parameters})
        with tempfile.TemporaryDirectory() as temp, patch.object(run_fixed_rules, 'run') as mocked:
            dashboard_worker.execute(Path(temp), {'model':'fixed_rules','dataset':'elliptic_pre','parameters':{'device':'cpu'}})
            mocked.assert_called_once_with(Path(temp)/'artifacts', 'elliptic_pre', evaluate=True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.make_sources(root); self.add_labels(root)
            out = root/'artifacts'
            run(out, 'paysim', root, evaluate=True)
            with patch.object(server, 'artifact_dir', return_value=out):
                detail = server.details({'model': 'fixed_rules', 'dataset': 'paysim'})
            self.assertFalse(detail['configuration']['training_performed'])
            self.assertTrue(detail['predictions_available'])
            self.assertEqual(detail['importance'], [])


if __name__ == '__main__':
    unittest.main()
