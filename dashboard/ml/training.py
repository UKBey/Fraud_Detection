"""Common training, validation threshold selection and artifact contract."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from dataset_adapters import ROOT, load, prepare_paysim
from legacy.train_ieee_cis import scores
from prediction_artifacts import export_predictions, data_revision


def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def encode(x,train_mask,categories=None):
    supplied = categories
    result,categories = {},{}
    for name in x:
        column = x[name]
        if not pd.api.types.is_numeric_dtype(column):
            values = column.astype('string')
            categories[name] = supplied[name] if supplied is not None else sorted(values[train_mask].dropna().unique().tolist())
            codes = pd.Categorical(values,categories=categories[name]).codes.astype('float32')
            codes[codes<0] = np.nan
            result[name] = codes
        else:
            result[name] = pd.to_numeric(column,errors='raise').replace([np.inf,-np.inf],np.nan).astype('float32')
    return pd.DataFrame(result,index=x.index),categories


def train(out,dataset,family,params,root=ROOT):
    out,root = Path(out),Path(root)
    out.mkdir(parents=True,exist_ok=True)
    print(f'Dataset={dataset} | model={family} | loading inputs',flush=True)
    if family in ('risk_rules','fixed_rules'):
        if dataset.startswith('paysim'):
            prepare_paysim(root)
        if family=='fixed_rules':
            from rules.run_fixed_rules import run
            metric = run(out,dataset,root,evaluate=True)
            config = json.loads((out/'fixed_config.json').read_text())
            config['features'] = config['inputs']
            # A separate directory preserves the label-free test export and its configuration.
            import tempfile
            with tempfile.TemporaryDirectory(dir=out) as temp:
                run(temp,dataset,root,split='validation',evaluate=True)
                shutil.copyfile(Path(temp)/'validation_predictions.csv',out/'validation_predictions.csv')
        else:
            from rules.train_risk_algorithm import train as run
            metric = run(out,dataset,root)
            config = json.loads((out/'risk_config.json').read_text())
            shutil.copyfile(out/'risk_validation_metrics.json',out/'validation_metrics.json')
        config.update(dataset=dataset,model=family,catalog_version=2)
        config['data_revision'] = data_revision(dataset,root)
        write_json(out/'config.json',config)
        shutil.copyfile(metric,out/'test_metrics.json')
        return out/'test_metrics.json'
    x,y,masks,context,payload,adapter = load(dataset,family,root)
    revision = data_revision(dataset,root)
    train_mask,val_mask,test_mask = (masks[s] for s in ('train','validation','test'))
    encoded,categories = encode(x,train_mask)
    weight = float((train_mask.sum()-y[train_mask].sum())/y[train_mask].sum())
    history,best,importance,values = {},None,'none',None
    feature_names = x.columns.tolist()
    settings = dict(params,seed=42,pos_weight_train_only=weight)
    if family in ('graphsage','gcn','gat'):
        if dataset.startswith('elliptic'):
            from gnn.train_elliptic_gnn import train_gnn
            model,settings,history,best,val_scores,test_scores = train_gnn(encoded.to_numpy(),y,payload['known'],payload['masks'],payload['edges'],params,'elliptic_'+family)
        else:
            from gnn.ieee_graphsage import train_graphsage
            gnn_params = dict(params,architecture=family,shared_nodes=adapter['graph_shared_nodes'])
            model,settings,history,best,val_scores,test_scores = train_graphsage(payload,encoded,y,masks,gnn_params)
        import torch
        torch.save(model,out/'model.pt')
    elif family in ('xgboost','behavioral_xgboost','graph_xgboost'):
        import xgboost as xgb
        settings.update(objective='binary:logistic',eval_metric='aucpr',tree_method='hist',
                        eta=params['learning_rate'],max_depth=params['max_depth'],scale_pos_weight=weight,nthread=4)
        actual = {k:settings[k] for k in ('objective','eval_metric','tree_method','eta','max_depth','scale_pos_weight','nthread','device','seed')}
        dtrain = xgb.QuantileDMatrix(encoded.loc[train_mask],label=y[train_mask])
        dval = xgb.QuantileDMatrix(encoded.loc[val_mask],label=y[val_mask],ref=dtrain)
        model = xgb.train(actual,dtrain,params['rounds'],evals=[(dtrain,'train'),(dval,'validation')],
                          early_stopping_rounds=params['early_stopping'],evals_result=history,verbose_eval=50)
        best = model.best_iteration+1
        val_scores = model.predict(dval,iteration_range=(0,best))
        test_scores = model.predict(xgb.DMatrix(encoded.loc[test_mask]),iteration_range=(0,best))
        model.save_model(out/'model.json')
        values = [model.get_score(importance_type='gain').get(c,0) for c in feature_names]
        importance = 'gain'
    elif family in ('catboost','lightgbm','lightgbm_extended'):
        native = encoded.copy()
        categorical = list(categories)
        for c in categorical:
            values = x[c].astype('string')
            native[c] = values.fillna('__missing__').astype(str) if family=='catboost' else pd.Categorical(values,categories=categories[c])
        if family=='catboost':
            from catboost import CatBoostClassifier
            actual = dict(iterations=params['rounds'],depth=params['max_depth'],learning_rate=params['learning_rate'],
                          loss_function='Logloss',eval_metric='PRAUC:type=Classic;use_weights=False',
                          class_weights=[1.,weight],random_seed=42,thread_count=4,allow_writing_files=False)
            model = CatBoostClassifier(**actual)
            # CatBoost requires numeric NaNs to remain numeric, categories are strings.
            model.fit(native.loc[train_mask],y[train_mask],cat_features=categorical,
                      eval_set=(native.loc[val_mask],y[val_mask]),early_stopping_rounds=params['early_stopping'],verbose=50)
            best = model.best_iteration_+1
            val_scores = model.predict_proba(native.loc[val_mask])[:,1]
            test_scores = model.predict_proba(native.loc[test_mask])[:,1]
            values,importance = model.get_feature_importance(),'catboost'
            model.save_model(str(out/'model.cbm'))
            recorded = model.get_evals_result()
            history = {'validation':{'aucpr':next(iter(recorded.get('validation',{}).values()),[])}}
        else:
            import lightgbm as lgb
            actual = dict(objective='binary',metric='None',learning_rate=params['learning_rate'],max_depth=params['max_depth'],
                          num_leaves=min(31,2**params['max_depth']),scale_pos_weight=weight,seed=42,num_threads=4,verbosity=-1)
            dtrain = lgb.Dataset(native.loc[train_mask],label=y[train_mask],categorical_feature=categorical)
            dval = lgb.Dataset(native.loc[val_mask],label=y[val_mask],reference=dtrain)
            recorded = {}
            def ap(predictions,data):
                return 'average_precision',float(average_precision_score(data.get_label(),predictions)),True
            model = lgb.train(actual,dtrain,params['rounds'],valid_sets=[dval],valid_names=['validation'],feval=ap,
                callbacks=[lgb.early_stopping(params['early_stopping']),lgb.log_evaluation(50),lgb.record_evaluation(recorded)])
            best = model.best_iteration
            val_scores = model.predict(native.loc[val_mask],num_iteration=best)
            test_scores = model.predict(native.loc[test_mask],num_iteration=best)
            values,importance = model.feature_importance(importance_type='gain'),'lightgbm_gain'
            history = {'validation':{'aucpr':recorded['validation']['average_precision']}}
            model.save_model(str(out/'model.txt'))
        settings.update(actual)
    elif family in ('logistic','forest'):
        import joblib
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        categorical = list(categories)
        numeric = [c for c in x if c not in categorical]
        native = encoded.copy()
        for c in categorical:
            native[c] = x[c].astype('string').fillna('__missing__').astype(str)
        numeric_pipe = make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler())
        preprocessing = ColumnTransformer([('numeric',numeric_pipe,numeric),
                    ('category',OneHotEncoder(handle_unknown='ignore',sparse_output=True),categorical)],sparse_threshold=1.)
        if family=='logistic':
            from sklearn.linear_model import LogisticRegression
            actual = dict(class_weight='balanced',max_iter=params['max_iter'],random_state=42)
            estimator = LogisticRegression(**actual)
        else:
            from sklearn.ensemble import RandomForestClassifier
            actual = dict(class_weight='balanced',n_estimators=params['trees'],max_depth=params['max_depth'],
                          min_samples_leaf=params['min_samples_leaf'],n_jobs=4,random_state=42)
            estimator = RandomForestClassifier(**actual)
        model = make_pipeline(preprocessing,estimator)
        model.fit(native.loc[train_mask],y[train_mask])
        val_scores = model.predict_proba(native.loc[val_mask])[:,1]
        test_scores = model.predict_proba(native.loc[test_mask])[:,1]
        feature_names = preprocessing.get_feature_names_out().tolist()
        values = np.abs(estimator.coef_[0]) if family=='logistic' else estimator.feature_importances_
        importance = 'absolute_standardized_coefficient' if family=='logistic' else 'impurity'
        settings.update(actual)
        joblib.dump(model,out/'model.joblib')
    else:
        raise ValueError('Unknown model family: '+family)
    val_scores = np.asarray(val_scores,dtype=np.float64)
    test_scores = np.asarray(test_scores,dtype=np.float64)
    if not np.isfinite(val_scores).all() or not np.isfinite(test_scores).all():
        raise ValueError('Model sonlu olmayan skor üretti.')
    p,r,t = precision_recall_curve(y[val_mask],val_scores)
    f1 = 2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
    threshold = float(t[np.argmax(f1)])
    validation = scores(y[val_mask],val_scores,threshold,'validation')
    validation['decision_threshold'] = threshold
    metrics = scores(y[test_mask],test_scores,threshold,'test')
    metrics.update(decision_threshold=threshold,frozen_validation_threshold=threshold,threshold_source='validation_f1',
                   threshold_was_optimized_on_test=False,best_iteration_from_validation=best,training_performed=True)
    config = dict(catalog_version=2,model=family,dataset=dataset,parameters=settings,features=x.columns.tolist(),
                  data_revision=revision,
                  categorical_train_values=categories,importance_kind=importance,adapter=adapter,
                  splits={s:dict(rows=int(m.sum()),fraud_rows=int(y[m].sum()),first_step=int(context.loc[m,'step'].min()),last_step=int(context.loc[m,'step'].max())) for s,m in masks.items()})
    for name,obj in [('config.json',config),('validation_metrics.json',validation),('test_metrics.json',metrics),('history.json',history)]:
        write_json(out/name,obj)
    if values is not None:
        pd.DataFrame({'feature':feature_names,'gain':values}).to_csv(out/'feature_importance.csv',index=False)
    if revision != data_revision(dataset,root):
        raise ValueError('Dataset files changed during training; repeat with stable inputs.')
    export_predictions(out,context.loc[val_mask],y[val_mask],val_scores,'validation')
    export_predictions(out,context.loc[test_mask],y[test_mask],test_scores,'test')
    print(f'Complete | F1={metrics["f1_score"]:.6f} | AP={metrics["pr_auc_average_precision"]:.6f} | validation threshold={threshold:.6f}',flush=True)
    return out/'test_metrics.json'
