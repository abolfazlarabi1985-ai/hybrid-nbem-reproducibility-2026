#!/usr/bin/env python3
"""Independently rebuild actual five-seed statistical tables from original fold JSONs.

Checks all 7,640 input keys, saved held-out predictions/probabilities and every
reported metric (unless --skip-metrics is selected), data/code digests, dataset
coverage, and compares independently derived outputs with the server CSVs.
Does not retrain or modify original input records. Full re-creation of CV folds
and OOF hashes is performed separately by code/nbem_fast_validate_analyze.py
with the original Python 3.10.11 / sklearn 1.7.2 environment.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

REPO=Path(__file__).resolve().parents[1]
CODE=REPO/'code'
sys.path.insert(0,str(CODE))
from repaired_models import VARIANT_KEYS,probability_diagnostics
from nbem_fast_validate_analyze import analyze, METRICS, MODELS, SEEDS5, SEEDS5 as EXACT_SEEDS

PAT=re.compile(r'^(.+?)__(.+?)__seed(\d+)__fold(\d+)\.json$')

def sha(file:Path):
    h=hashlib.sha256()
    with file.open('rb') as fd:
        for chunk in iter(lambda:fd.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def compare_tables(actual:Path,reference:Path):
    for name,keys in [('per_dataset_equal_weight.csv',['dataset','model']),
                      ('overall_equal_dataset_means.csv',['model']),
                      ('paired_wilcoxon_holm.csv',['metric','model_a','model_b'])]:
        aa=pd.read_csv(actual/name).sort_values(keys).reset_index(drop=True)
        bb=pd.read_csv(reference/name).sort_values(keys).reset_index(drop=True)
        if list(aa.columns)!=list(bb.columns) or len(aa)!=len(bb):
            raise RuntimeError('Different table schema: '+name)
        for field in keys:
            if not aa[field].equals(bb[field]):raise RuntimeError('Table key mismatch: '+name)
        for col in aa.columns:
            if col in keys:continue
            if col in ('dataset','model','metric','model_a','model_b'):continue
            if not np.allclose(aa[col].to_numpy(dtype=float),bb[col].to_numpy(dtype=float),rtol=0,atol=1e-9):
                diff=np.max(np.abs(aa[col].to_numpy(dtype=float)-bb[col].to_numpy(dtype=float)))
                raise RuntimeError('Original CSV differs from fold-derived statistics in '+name+' / '+col+f' max_diff={diff}')
        print('MATCH',name,'rows',len(aa),flush=True)


def audit(root:Path,data:Path|None,output:Path,skip_metrics:bool):
    manifest=json.loads((root/'run_manifest.json').read_text(encoding='utf8'))
    published=json.loads((REPO/'provenance'/'run_manifest_public.json').read_text(encoding='utf8'))
    assert sha(root/'run_manifest.json')==published['publication_metadata']['original_run_manifest_sha256'], 'Original manifest hash mismatch'
    assert manifest['sources']==published['sources'], 'Recorded source list mismatch'
    for name,sig in manifest['sources'].items():
        assert sha(CODE/name)==sig,'Scientific file changed: '+name
    data_hashes=json.loads((root/'dataset_hashes.json').read_text(encoding='utf8'))
    if data is not None:
        files=list((data/'datasets'/'processed').glob('*/*.csv'))
        if len(files)!=20:raise RuntimeError('Missing data CSVs')
        for f in files:
            if sha(f)!=data_hashes[f.stem]:raise RuntimeError('Original CSV differs: '+str(f))
        print('PASS 20 dataset source SHA-256 signatures',flush=True)
    folds=sorted((root/'folds').glob('*.json'))
    if len(folds)!=7640:raise RuntimeError('Expected 7640 result records, found '+str(len(folds)))
    keys=set();counts=Counter();rows=[]
    for i,f in enumerate(folds,1):
        m=PAT.fullmatch(f.name)
        if not m:raise RuntimeError('Unexpected filename: '+f.name)
        ds,model,seed_s,fold_s=m.groups()
        seed,fold=int(seed_s),int(fold_s)
        key=(ds,model,seed,fold)
        if key in keys:raise RuntimeError('Duplicate fold: '+repr(key))
        keys.add(key)
        if ds not in data_hashes or model not in MODELS or seed not in EXACT_SEEDS:
            raise RuntimeError('Unknown dataset/model/seed: '+str(key))
        r=json.loads(f.read_text(encoding='utf8'))
        if (r['dataset'],r['model'],r['seed'],r['fold'])!=key:
            raise RuntimeError('Fold filename/body mismatch: '+f.name)
        if r['source_data_sha256']!=data_hashes[ds] or r['source_code_sha256']!=manifest['sources']['run_repaired.py']:
            raise RuntimeError('Run provenance mismatch: '+f.name)
        if model in VARIANT_KEYS:
            if len(r.get('inner_proof',[]))<2 or r.get('implementation_audit',{}).get('mlp_early_stopping') is not False:
                raise RuntimeError('OOF implementation proof missing: '+f.name)
        if not skip_metrics:
            y=np.asarray(r['y_true'],dtype=int)
            predicted=np.asarray(r['y_pred'],dtype=int)
            p=np.asarray(r['proba'],dtype=float)
            if (len(y)!=r['test_count'] or p.shape!=(len(y),r['class_count'])
                or not np.isfinite(p).all() or (p<0).any()
                or not np.allclose(p.sum(axis=1),1,rtol=0,atol=1e-6)
                or not np.array_equal(predicted,p.argmax(axis=1))):
                raise RuntimeError('Bad held-out probabilities/labels in '+f.name)
            actual={'accuracy':accuracy_score(y,predicted),
                    'f1_weighted':f1_score(y,predicted,average='weighted',zero_division=0),
                    'f1_macro':f1_score(y,predicted,average='macro',zero_division=0),
                    **probability_diagnostics(y,p)}
            for met,val in actual.items():
                if not np.isclose(val,r[met],atol=1e-9,rtol=0):
                    raise RuntimeError('Metrics mismatch: '+f.name+' / '+met)
        rows.append({k:r[k] for k in ('dataset','model','seed','fold')+METRICS})
        counts[(ds,model,seed)]+=1
        if i%500==0:print('AUDIT',i,'/',len(folds),flush=True)
    if len(counts)!=20*8*5:raise RuntimeError('Not all dataset/model/seed combinations are represented')
    for ds in data_hashes:
        for sd in EXACT_SEEDS:
            nc={counts[(ds,mod,sd)] for mod in MODELS}
            if len(nc)!=1:raise RuntimeError('Inconsistent fold count for '+ds+'/'+str(sd))
    output.mkdir(parents=True,exist_ok=True)
    report={'record_files':7640,'validated_files':7640,'expected_records':7640,
            'datasets':20,'seeds':5,'models':list(MODELS),
            'no_errors':True,'coverage_complete':True,
            'verification_kind':'independent_fold_record_and_metric_recalculation',
            'skip_metrics':skip_metrics,
            'note':'Statistical agreement is not a full model rerun or independent CV reconstruction.'}
    analyze(rows,output,report)
    compare_tables(output,REPO/'results'/'summary')
    print('PASS: Actual fold JSONs reproduce all saved statistical tables.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results-root',type=Path,required=True)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--output',type=Path,default=REPO/'workspace'/'audit_from_raw')
    p.add_argument('--skip-metrics',action='store_true',help='Faster source/table check; does not check numerical prediction metrics')
    a=p.parse_args()
    try:audit(a.results_root,a.data_root,a.output,a.skip_metrics)
    except Exception as exc:
        print('FAIL:',exc,file=sys.stderr,flush=True)
        sys.exit(2)
