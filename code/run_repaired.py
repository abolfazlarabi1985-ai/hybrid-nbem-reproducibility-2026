#!/usr/bin/env python3
"""Real-data, nested group-aware OOF experimental runner for professor-requested repairs.

NEW EXPERIMENT: results MUST NOT be pasted into the article until validated.
Never modifies source CSVs or archived files. No network or uploads.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, platform, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from sklearn.exceptions import ConvergenceWarning

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from repaired_models import (RepairedPreprocessor,VARIANT_KEYS,fit_branch_pool,
                             pooled_probabilities,make_meta_matrix,probability_diagnostics)
from run_stage1_compat import inner_splits  # vendor copy, follows historical fold protocol

spec=importlib.util.spec_from_file_location('nbem_historical_readonly',HERE/'nbem_article_experiments_v4_EXACT_USED.py')
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
warnings.filterwarnings('default',category=ConvergenceWarning)

DEFAULT_SEEDS='13,21,42,87,123,156304,266458,273103,370882,41762,43529,503966,519965,535886,627018,648362,65932,663649,69887,934243'
MODELS=tuple(VARIANT_KEYS)+('nbem_prop','random_forest')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda:fh.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def fit_oof_variants(variants,df_tr,df_te,y_tr,classes,target,seed,groups_tr,
                     inner_folds,mlp_iter,n_bins,max_mlp_features):
    """All meta labels are outer-training only; no outer-test access until fit ends."""
    splits,strategy=inner_splits(y_tr,seed,groups_tr,inner_folds)
    oof={name:np.full((len(y_tr),len(VARIANT_KEYS[name])*len(classes)),np.nan) for name in variants}
    proofs=[]; total_fit=0.
    for j,(tr,va) in enumerate(splits):
        start=time.perf_counter()
        p=RepairedPreprocessor(old,n_bins,max_mlp_features).fit(df_tr.iloc[tr],target)
        data_tr=p.transform(df_tr.iloc[tr]);data_va=p.transform(df_tr.iloc[va])
        pool=fit_branch_pool(variants,data_tr,y_tr[tr],int(seed*100+j),mlp_iter,old)
        pred=pooled_probabilities(pool,data_va,classes,old)
        for name in variants:
            oof[name][va,:]=make_meta_matrix(pred,name)
        total_fit+=time.perf_counter()-start
        if groups_tr is not None and set(groups_tr[tr]).intersection(set(groups_tr[va])):
            raise AssertionError('Inner group leakage')
        proofs.append({'fold':j+1,'train_n':int(len(tr)),'validation_n':int(len(va)),
                       'train_index_sha256':hashlib.sha256(np.asarray(tr,dtype=np.int64).tobytes()).hexdigest(),
                       'validation_index_sha256':hashlib.sha256(np.asarray(va,dtype=np.int64).tobytes()).hexdigest(),
                       'group_overlap':False if groups_tr is not None else None})
    fitted_meta={}
    for name in variants:
        if not np.isfinite(oof[name]).all():raise AssertionError('OOF incomplete for '+name)
        fitted_meta[name]=LogisticRegression(max_iter=1000,random_state=seed).fit(oof[name],y_tr)
    start=time.perf_counter()
    final_p=RepairedPreprocessor(old,n_bins,max_mlp_features).fit(df_tr,target)
    final_tr=final_p.transform(df_tr);final_te=final_p.transform(df_te)
    final_pool=fit_branch_pool(variants,final_tr,y_tr,seed,mlp_iter,old)
    test_branch=pooled_probabilities(final_pool,final_te,classes,old)
    total_fit+=time.perf_counter()-start
    results={}
    for name in variants:
        pred_start=time.perf_counter()
        meta=fitted_meta[name]
        mat=make_meta_matrix(test_branch,name)
        p=old.align_proba(meta.predict_proba(mat),meta.classes_,classes)
        label=classes[np.argmax(p,axis=1)]
        results[name]=(label,p,time.perf_counter()-pred_start,{k:test_branch[k] for k in VARIANT_KEYS[name]})
    return results,total_fit,strategy,proofs,{
        'mlp_input_dimension':final_te['mlp_feature_count'],
        'dependency_pairs':[(int(a),int(b)) for a,b in final_pool['dependency'].pairs_] if 'dependency' in final_pool else [],
        'dependency_pair_scores':final_pool['dependency'].pair_scores_ if 'dependency' in final_pool else [],
        'dependency_screening_train_rows':final_pool['dependency'].screened_n_ if 'dependency' in final_pool else None,
        'mlp_early_stopping':False,
        'mlp_batch_size':'auto (min(200, train size))',
        'mlp_optimizer':'adam',
    }

def fit_baseline(name,df_tr,df_te,y_tr,classes,target,seed,n_bins,mlp_features):
    start=time.perf_counter()
    p=RepairedPreprocessor(old,n_bins,mlp_features).fit(df_tr,target)
    a=p.transform(df_tr); b=p.transform(df_te)
    if name=='nbem_prop':
        model=old.NBEMClassifier().fit(a,y_tr)
        q=model.predict_proba(b)
    elif name=='random_forest':
        model=RandomForestClassifier(n_estimators=200,criterion='entropy',random_state=seed,n_jobs=1)
        model.fit(a['X_mlp'],y_tr)
        q=model.predict_proba(b['X_mlp'])
    else:raise ValueError(name)
    fit_sec=time.perf_counter()-start
    q=old.align_proba(q,model.classes_,classes)
    return classes[np.argmax(q,axis=1)],q,fit_sec,0.


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',type=Path,required=True,help='Path that CONTAINS datasets/processed; local_data on the supplied server')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--config',type=Path,default=HERE/'dataset_config_v4_bank_corrected_final.json')
    ap.add_argument('--datasets',default='all')
    ap.add_argument('--models',default=','.join(MODELS))
    ap.add_argument('--seeds',default=DEFAULT_SEEDS)
    ap.add_argument('--outer-folds',type=int,default=10)
    ap.add_argument('--inner-folds',type=int,default=3)
    ap.add_argument('--mlp-iter',type=int,default=300)
    ap.add_argument('--n-bins',type=int,default=5)
    ap.add_argument('--max-mlp-features',type=int,default=100000)
    ap.add_argument('--max-outer-folds',type=int,default=0,help='DEBUG PILOT ONLY, never publish')
    args=ap.parse_args()
    if args.outer_folds<2 or args.inner_folds<2 or args.mlp_iter<5 or args.n_bins<2 or args.max_outer_folds<0:
        ap.error('Invalid fold/iteration settings')
    requested=[m.strip() for m in args.models.split(',')]
    if not requested or len(set(requested))!=len(requested) or not set(requested).issubset(MODELS):
        ap.error('Invalid or duplicate --models')
    seeds=[int(v) for v in args.seeds.split(',')]
    if not seeds or len(seeds)!=len(set(seeds)) or min(seeds)<0:ap.error('Invalid seed list')
    variants=[m for m in requested if m in VARIANT_KEYS]
    config=json.loads(args.config.read_text(encoding='utf8'))
    files=old.find_datasets(args.data_root,use_canonical_20=True)
    if args.datasets!='all':
        wanted=set(x.strip() for x in args.datasets.split(','))
        files=[f for f in files if old.canonical_dataset_key(f) in wanted]
        if set(old.canonical_dataset_key(f) for f in files)!=wanted:ap.error('Missing requested dataset')
    if not files:ap.error('No datasets found; confirm --data-root points to local_data/')
    if args.datasets=='all' and len(files)!=len(old.CANONICAL_20_DATASETS):
        ap.error('Full benchmark requires all 20 datasets; found %d. Refusing a misleading partial run.' % len(files))
    args.output.mkdir(parents=True,exist_ok=True)
    config_sha=sha(args.config)
    src={p.name:sha(p) for p in [Path(__file__),HERE/'repaired_models.py',HERE/'run_stage1_compat.py',HERE/'nbem_article_experiments_v4_EXACT_USED.py',args.config]}
    provenance={'sources':src,'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'python':platform.python_version(),
        'versions':{s:__import__(s).__version__ for s in ['numpy','pandas','scipy','sklearn']},
        'scientific_status':'REVIEW_REQUIRED__NOT_PUBLISHED',
        'pilot':bool(args.max_outer_folds or len(files)!=20 or len(seeds)!=20),
        'model_qualification':{'nbem_prop':'historical proportion-weighted proxy, not original NBEM+AutoTFS',
             'matched_no_type_proxy':'not strict parameter-count matched',
             'generic_stack':'conventional three-branch baseline, not exact capacity match'}}
    manifest=args.output/'run_manifest.json'
    if manifest.exists():
        previous=json.loads(manifest.read_text(encoding='utf8'))
        if previous!=provenance:raise RuntimeError('Output directory contains a different run. Choose new --output')
    else:manifest.write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf8')
    hashes={old.canonical_dataset_key(f):sha(f) for f in files}
    dh=args.output/'dataset_hashes.json'
    if dh.exists() and json.loads(dh.read_text(encoding='utf8'))!=hashes:
        raise RuntimeError('Input datasets changed; choose a fresh --output directory')
    dh.write_text(json.dumps(hashes,indent=2),encoding='utf8')
    audit=[]
    for file in files:
        d=old.prepare_dataset(file,config)
        audit.append({'dataset':d.key,'rows':len(d.df),'group_column':d.group_column,
                      'dropped_columns':d.dropped_columns,'critical_issues':d.critical_issues})
        (args.output/'dataset_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
        if d.critical_issues:raise RuntimeError('CRITICAL dataset audit '+d.key+': '+repr(d.critical_issues))
        y=LabelEncoder().fit_transform(d.df[d.target].astype(str))
        classes=np.unique(y)
        for seed in seeds:
            cv=old.make_cv_plan(y,seed,args.outer_folds,d.df,d.groups,prefer_grouped=d.groups is not None)
            fold_splits=cv.splits[:args.max_outer_folds] if args.max_outer_folds else cv.splits
            for fold,(tr,te) in enumerate(fold_splits,1):
                if set(tr).intersection(set(te)):raise AssertionError('Outer train/test overlap')
                if d.groups is not None and set(d.groups[tr]).intersection(set(d.groups[te])):
                    raise AssertionError('Outer group leakage')
                if len(np.unique(y[tr]))<2:raise ValueError('Outer train has fewer than two classes')
                target_paths={m:args.output/'folds'/f'{d.key}__{m}__seed{seed}__fold{fold}.json' for m in requested}
                pending=[m for m in requested if not target_paths[m].exists()]
                for m in requested:
                    if m not in pending:
                        rec=json.loads(target_paths[m].read_text(encoding='utf8'))
                        if rec['source_data_sha256']!=hashes[d.key] or rec['model']!=m:
                            raise RuntimeError('Invalid cached record. Never mix runs.')
                if not pending:continue
                train=d.df.iloc[tr];test=d.df.iloc[te]
                results={};pooled_info={};total_fit=0.;strategy='single_model';proof=[]
                if any(m in VARIANT_KEYS for m in pending):
                    # Fit all requested variants together, cache shared branches.
                    run_variants=[m for m in requested if m in VARIANT_KEYS]
                    bundle,total_fit,strategy,proof,pooled_info=fit_oof_variants(
                        run_variants,train,test,y[tr],classes,d.target,seed,
                        None if d.groups is None else d.groups[tr],args.inner_folds,
                        args.mlp_iter,args.n_bins,args.max_mlp_features)
                    for m in pending:
                        if m in bundle:
                            pred,p,pred_seconds,branches=bundle[m]
                            results[m]=(pred,p,total_fit,pred_seconds,branches)
                for m in pending:
                    if m not in results:
                        pred,p,fit_seconds,pred_seconds=fit_baseline(m,train,test,y[tr],classes,d.target,
                                                                    seed,args.n_bins,args.max_mlp_features)
                        results[m]=(pred,p,fit_seconds,pred_seconds,{})
                for m in pending:
                    pred,p,fit_seconds,pred_seconds,branch_test=results[m]
                    diagnostics=probability_diagnostics(y[te],p)
                    branch_diag={k:probability_diagnostics(y[te],v) for k,v in branch_test.items()}
                    rec={'dataset':d.key,'model':m,'seed':int(seed),'fold':int(fold),'cv_protocol':cv.protocol,
                        'outer_folds_planned':len(cv.splits),'is_pilot':provenance['pilot'],
                        'grouped':d.groups is not None,'outer_group_overlap':False if d.groups is not None else None,
                        'train_count':len(tr),'test_count':len(te),'class_count':len(classes),
                        'accuracy':float(accuracy_score(y[te],pred)),
                        'f1_weighted':float(f1_score(y[te],pred,average='weighted',zero_division=0)),
                        'f1_macro':float(f1_score(y[te],pred,average='macro',zero_division=0)),
                        **diagnostics,'branch_calibration_diagnostics':branch_diag,
                        'fit_seconds_shared_when_applicable':float(fit_seconds),'predict_seconds':float(pred_seconds),
                        'inner_strategy':strategy if m in VARIANT_KEYS else 'not_applicable',
                        'inner_proof':proof if m in VARIANT_KEYS else [],
                        'implementation_audit':pooled_info if m in VARIANT_KEYS else {},
                        'test_indices':list(map(int,te)),
                        'y_true':list(map(int,y[te])), 'y_pred':list(map(int,pred)),
                        'proba':np.asarray(p,dtype=float).tolist(),
                        'source_data_sha256':hashes[d.key],
                        'source_code_sha256':src['run_repaired.py']}
                    target_paths[m].parent.mkdir(parents=True,exist_ok=True)
                    tmp=target_paths[m].with_suffix('.tmp');tmp.write_text(json.dumps(rec,ensure_ascii=False,allow_nan=False),encoding='utf8')
                    tmp.replace(target_paths[m])
                    print('DONE',d.key,m,'seed',seed,'fold',fold,'wF1',round(rec['f1_weighted'],4),'mF1',round(rec['f1_macro'],4),flush=True)
    print('Run complete. Results require independent validation before publication.',flush=True)

if __name__=='__main__':main()
