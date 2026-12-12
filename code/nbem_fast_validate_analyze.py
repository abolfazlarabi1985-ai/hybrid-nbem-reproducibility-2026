#!/usr/bin/env python3
"""Read-only independent one-pass validation + equal-dataset analysis.

Only reads fold JSON and original data, never trains, deletes, or edits them.
Designed for original 5-seed and supplementary 15-seed run manifests.
Requires scientific source hashes, CV indices, inner OOF proof, held-out
metrics/probabilities, group separation, and complete fold coverage.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib, json, os, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from run_stage1_compat import inner_splits
from repaired_models import VARIANT_KEYS, probability_diagnostics
import run_repaired as experiment

CODE = Path(__file__).resolve().parent
PAT = re.compile(r'^(.+?)__(.+?)__seed(\d+)__fold(\d+)\.json$')
METRICS = ('f1_weighted','f1_macro','accuracy','log_loss','brier_multiclass','ece_10bins')
SEEDS5 = (13,21,42,87,123)
ALL20 = tuple(map(int, experiment.DEFAULT_SEEDS.split(',')))
MODELS = experiment.MODELS


def shafile(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def write_atomic(path, content):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.writing')
    with temp.open('w',encoding='utf-8',newline='') as out:out.write(content)
    os.replace(str(temp),str(path))

def write_json(path,thing):
    write_atomic(path,json.dumps(thing,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def fingerprint(files):
    h=hashlib.sha256()
    for f in sorted(files,key=lambda p:str(p)):
        st=f.stat()
        h.update(('%s\t%d\t%d\n'%(f.name,st.st_size,st.st_mtime_ns)).encode('utf-8'))
    return h.hexdigest()

def holm(vals):
    v=np.asarray(vals,dtype=float);o=np.empty(len(v));last=0.
    for j,k in enumerate(np.argsort(v)):
        last=max(last,min(1.,(len(v)-j)*v[k]));o[k]=last
    return o

def analyze(rows, outdir, status, allow_partial=False):
    df=pd.DataFrame(rows,columns=('dataset','model','seed','fold')+METRICS)
    if len(df)==0:raise RuntimeError('No validated metrics to analyze')
    ds=df.groupby(['dataset','model','seed'],as_index=False)[list(METRICS)].mean().groupby(['dataset','model'],as_index=False)[list(METRICS)].mean()
    outdir.mkdir(parents=True,exist_ok=True)
    # No partially-written tables are exposed before validation succeeds.
    for name, frame in [('per_dataset_equal_weight.csv',ds),('overall_equal_dataset_means.csv',ds.groupby('model',as_index=False)[list(METRICS)].mean())]:
        write_atomic(outdir/name,frame.to_csv(index=False,float_format='%.12g'))
    if allow_partial and ds['dataset'].nunique()!=20:
        write_json(outdir/'analysis_status.json',status)
        print('TEST/PARTIAL: Descriptive CSV only, no 20-dataset inferential statistics',flush=True)
        return
    pairs=[('hybrid_corrected',b) for b in ('matched_no_type_proxy','generic_stack','no_dependency','no_adaptive','no_mlp','nbem_prop','random_forest')]
    tested=[]
    for metric in ('f1_weighted','f1_macro'):
        p=ds.pivot(index='dataset',columns='model',values=metric)
        rows_for_metric=[]
        for a,b in pairs:
            if a not in p or b not in p:raise RuntimeError('Missing model for comparison: '+a+' / '+b)
            sub=p[[a,b]].dropna();diff=sub[a].to_numpy()-sub[b].to_numpy()
            if len(diff)!=20:raise RuntimeError('Cannot infer 20-dataset statistics from %d data sets'%len(diff))
            pv=float(wilcoxon(diff).pvalue) if np.any(np.abs(diff)>1e-12) else 1.
            rng=np.random.RandomState(1049)
            boots=np.mean(rng.choice(diff,size=(5000,len(diff)),replace=True),axis=1)
            rows_for_metric.append({'metric':metric,'model_a':a,'model_b':b,'datasets':len(diff),
                'mean_delta_a_minus_b':float(diff.mean()),'median_delta':float(np.median(diff)),
                'wins':int((diff>1e-12).sum()),'losses':int((diff< -1e-12).sum()),'ties':int((np.abs(diff)<=1e-12).sum()),
                'p_raw':pv,'bootstrap95_low':float(np.quantile(boots,.025)),'bootstrap95_high':float(np.quantile(boots,.975))})
        for row,adj in zip(rows_for_metric,holm([r['p_raw'] for r in rows_for_metric])):row['p_holm']=float(adj)
        tested.extend(rows_for_metric)
    write_atomic(outdir/'paired_wilcoxon_holm.csv',pd.DataFrame(tested).to_csv(index=False,float_format='%.12g'))
    write_json(outdir/'analysis_status.json',status)


def run(inputs, data_root, outdir, expected_seeds, log_every=64, allow_partial=False):
    print('START one-pass validation and analysis; NO training',flush=True)
    begin=time.monotonic()
    files=[];file_inputs=[];manifests=[];source_hashes=None;data_hashes={};expected_models=None
    for folder in inputs:
        manifest_path=folder/'run_manifest.json'
        if not manifest_path.is_file():raise RuntimeError('Missing provenance: '+str(manifest_path))
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if source_hashes is None:source_hashes=manifest['sources']
        elif source_hashes!=manifest['sources']:raise RuntimeError('Scientific source SHA-256 differs between inputs')
        for name,digest in manifest['sources'].items():
            target=CODE/name
            if not target.is_file() or shafile(target)!=digest:raise RuntimeError('SCIENTIFIC SOURCE HASH MISMATCH: '+str(target))
        args=manifest['arguments']
        if args['models']!=','.join(MODELS):raise RuntimeError('Unexpected model list in '+str(folder))
        if args['datasets']!='all' or int(args['outer_folds'])!=10 or int(args['inner_folds'])!=3 or int(args['mlp_iter'])!=300:
            if not allow_partial:raise RuntimeError('Unexpected CV/hyperparameter protocol in '+str(folder))
        if manifests:
            prev=manifests[0]['arguments']
            for k in ('models','outer_folds','inner_folds','mlp_iter','n_bins','max_mlp_features','max_outer_folds','data_root'):
                if str(args[k])!=str(prev[k]):raise RuntimeError('Run protocol mismatch between inputs: '+k)
            if manifest['python']!=manifests[0]['python'] or manifest['versions']!=manifests[0]['versions']:
                raise RuntimeError('Python/library versions differ between input runs')
        manifests.append(manifest)
        hashes_path=folder/'dataset_hashes.json'
        if not hashes_path.is_file():raise RuntimeError('Missing dataset SHA256 inventory: '+str(hashes_path))
        for k,v in json.loads(hashes_path.read_text(encoding='utf-8')).items():
            if k in data_hashes and data_hashes[k]!=v:raise RuntimeError('Dataset hash mismatch between runs: '+k)
            data_hashes[k]=v
        ff=list((folder/'folds').glob('*.json'))
        if not ff:raise RuntimeError('No fold JSONs in '+str(folder))
        files.extend(ff);file_inputs.extend([folder]*len(ff))
    canonical=(tuple(manifests[0]['arguments']['datasets'].split(','))
               if allow_partial and manifests[0]['arguments']['datasets']!='all'
               else tuple(experiment.old.CANONICAL_20_DATASETS))
    if allow_partial:
        expected_seeds=tuple(map(int,manifests[0]['arguments']['seeds'].split(',')))
    listed={}
    for path in files:
        match=PAT.fullmatch(path.name)
        if not match:raise RuntimeError('Unrecognized fold filename: '+path.name)
        ds,model,seed_s,fold_s=match.groups();seed=int(seed_s);fold=int(fold_s)
        key=(ds,model,seed,fold)
        if key in listed:raise RuntimeError('Duplicate fold key across inputs: '+repr(key))
        listed[key]=path
    found_seeds=set(k[2] for k in listed)
    if not found_seeds.issubset(set(expected_seeds)) or len(set(expected_seeds))!=len(expected_seeds):raise RuntimeError('Unexpected seed values in fold JSON')
    for manifest in manifests:
        seeds=tuple(map(int,manifest['arguments']['seeds'].split(',')))
        if not set(seeds).issubset(expected_seeds):raise RuntimeError('Manifest declares seed outside expected list')
    actual_hash=fingerprint(files)
    print('INPUT RECORDS:',len(files),'DATASETS:',len(canonical),'SEEDS:',len(expected_seeds),'INVENTORY SHA:',actual_hash,flush=True)
    root=Path(data_root)
    discovered={experiment.old.canonical_dataset_key(p):p for p in experiment.old.find_datasets(root,True)}
    errors=[];count=Counter();metric_rows=[];processed=0;expected_total=0
    for ds in canonical:
        if ds not in discovered:
            errors.append('Dataset not found: '+ds);continue
        if ds not in data_hashes:
            errors.append('Data hash missing: '+ds);continue
        path=discovered[ds];got=shafile(path)
        if got!=data_hashes[ds]:errors.append('Input data hash changed: '+ds);continue
        config=json.loads((CODE/'dataset_config_v4_bank_corrected_final.json').read_text(encoding='utf8'))
        prepared=experiment.old.prepare_dataset(path,config)
        if prepared.critical_issues:errors.append('Critical dataset issue '+ds+': '+repr(prepared.critical_issues));continue
        y=LabelEncoder().fit_transform(prepared.df[prepared.target].astype(str))
        for seed in expected_seeds:
            cv=experiment.old.make_cv_plan(y,seed,10,prepared.df,prepared.groups,prepared.groups is not None)
            expected_folds=(min(int(manifests[0]['arguments']['max_outer_folds']),len(cv.splits))
                            if allow_partial and int(manifests[0]['arguments']['max_outer_folds']) else len(cv.splits))
            expected_total+=expected_folds*len(MODELS)
            for fold,(train,test) in enumerate(cv.splits[:expected_folds],1):
                inner_cache=None
                for model in MODELS:
                    key=(ds,model,seed,fold)
                    f=listed.get(key)
                    if f is None:
                        if len(errors)<30:errors.append('MISSING '+repr(key))
                        continue
                    try:
                        r=json.loads(f.read_text(encoding='utf-8'))
                        if (r['dataset'],r['model'],int(r['seed']),int(r['fold']))!=key:raise ValueError('Filename/record key mismatch')
                        if r['source_code_sha256']!=source_hashes['run_repaired.py']:raise ValueError('Source code SHA mismatch')
                        if r['source_data_sha256']!=got:raise ValueError('Input data SHA mismatch')
                        if r['is_pilot'] is not True and len(expected_seeds)!=20:raise ValueError('Unexpected pilot flag')
                        yt=np.asarray(r['y_true'],dtype=np.int64);yp=np.asarray(r['y_pred'],dtype=np.int64)
                        proba=np.asarray(r['proba'],dtype=float)
                        if r['test_indices']!=list(map(int,test)):raise ValueError('Outer fold indices mismatch')
                        if not np.array_equal(yt,y[test]):raise ValueError('Held-out labels mismatch')
                        if (len(yt)!=int(r['test_count']) or len(train)!=int(r['train_count'])
                            or int(r['class_count'])!=len(np.unique(y))
                            or int(r['outer_folds_planned'])!=len(cv.splits)
                            or r['cv_protocol']!=cv.protocol
                            or bool(r['grouped'])!=(prepared.groups is not None)
                            or proba.shape!=(len(yt),int(r['class_count']))):
                            raise ValueError('Test/model/CV shape or protocol mismatch')
                        if len(set(train)&set(test))!=0:raise ValueError('Outer indices overlap')
                        if prepared.groups is not None and set(prepared.groups[train])&set(prepared.groups[test]):
                            raise ValueError('Outer groups overlap')
                        if not np.isfinite(proba).all() or (proba<0).any() or not np.allclose(proba.sum(axis=1),1,atol=1e-6):
                            raise ValueError('Invalid posterior probabilities')
                        if not np.array_equal(yp,proba.argmax(axis=1)):raise ValueError('Labels do not match probabilities')
                        if model in VARIANT_KEYS:
                            if inner_cache is None:
                                splits,_=inner_splits(y[train],seed,None if prepared.groups is None else prepared.groups[train],int(manifests[0]['arguments']['inner_folds']))
                                inner_cache=[]
                                for itr,iva in splits:
                                    if prepared.groups is not None and set(prepared.groups[train][itr])&set(prepared.groups[train][iva]):
                                        raise ValueError('Inner group overlap')
                                    inner_cache.append((hashlib.sha256(np.asarray(itr,dtype=np.int64).tobytes()).hexdigest(),
                                                        hashlib.sha256(np.asarray(iva,dtype=np.int64).tobytes()).hexdigest()))
                            proof=r.get('inner_proof',[])
                            if len(proof)!=len(inner_cache) or len(proof)<2:raise ValueError('Inner OOF proof missing')
                            for one,correct in zip(proof,inner_cache):
                                if (one.get('train_index_sha256'),one.get('validation_index_sha256'))!=correct:
                                    raise ValueError('Inner OOF hash differs')
                            if r.get('implementation_audit',{}).get('mlp_early_stopping') is not False:
                                raise ValueError('Non-group-safe internal MLP validation')
                        actual={'accuracy':accuracy_score(yt,yp),
                            'f1_weighted':f1_score(yt,yp,average='weighted',zero_division=0),
                            'f1_macro':f1_score(yt,yp,average='macro',zero_division=0),**probability_diagnostics(yt,proba)}
                        for metric,value in actual.items():
                            if not np.isclose(float(r[metric]),float(value),atol=1e-9):raise ValueError('Metric mismatch: '+metric)
                        count[(ds,model,seed)]+=1
                        metric_rows.append({k:r[k] for k in ('dataset','model','seed','fold')+METRICS})
                    except Exception as ex:
                        if len(errors)<30:errors.append('%s :: %s'%(f.name,ex))
                    processed+=1
                    if processed%log_every==0:
                        print('CHECKED %d/%d | dataset=%s seed=%s | errors=%d | elapsed=%.1f min'%(
                            processed,len(listed),ds,seed,len(errors),(time.monotonic()-begin)/60),flush=True)
            print('DATASET SEED DONE',ds,seed,'checked total',processed,flush=True)
        # dataframe/y group references drop per-dataset to limit peak memory.
        del prepared,y
    extra=set(listed)-set((d,m,s,f) for d in canonical for s in expected_seeds for m in MODELS for f in range(1,11))
    if extra:errors.append('Unexpected record keys: '+repr(sorted(extra)[:5]))
    for ds in canonical:
        for seed in expected_seeds:
            nums=[count[(ds,m,seed)] for m in MODELS]
            if len(set(nums))!=1:errors.append('Asymmetric model fold count: %s seed %d'%(ds,seed))
    complete=(not errors and processed==expected_total and len(files)==expected_total and len(metric_rows)==expected_total)
    status={'timestamp':datetime.now().astimezone().isoformat(),
            'partial_test_mode':bool(allow_partial),
            'record_files':len(files),'validated_files':len(metric_rows),'expected_records':expected_total,
            'datasets':len(canonical),'seeds':len(expected_seeds),'seed_values':list(expected_seeds),
            'models':list(MODELS),'no_errors':not errors,'coverage_complete':complete,
            'full_20x20_verified_with_source_data':bool(complete and len(expected_seeds)==20 and len(canonical)==20 and not allow_partial),
            'source_code_sha256':source_hashes['run_repaired.py'],
            'data_sha256_verified':bool(not any('hash' in e.lower() for e in errors)),
            'file_inventory_sha256':actual_hash,'errors':errors[:30],
            'scientific_note':'File consistency/CV checks do not establish causal novelty, AutoTFS equivalence, MLP convergence, or superiority.'}
    write_json(outdir/'validation_report.json',status)
    if not complete:
        print('VALIDATION FAILED: See',outdir/'validation_report.json','errors=',errors[:5],flush=True)
        return 2
    analyze(metric_rows,outdir/'ANALYSIS',status,allow_partial=allow_partial)
    print('SUCCESS: validated %d/%d files and completed statistics in %.1f min'%(
        len(metric_rows),expected_total,(time.monotonic()-begin)/60),flush=True)
    print('OUTPUT:',outdir,'and',outdir/'ANALYSIS',flush=True)
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,nargs='+',required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',choices=['5','20'],default='5')
    p.add_argument('--progress-every',type=int,default=64)
    p.add_argument('--allow-partial',action='store_true',help='Only synthetic development fixtures; results will not pass full coverage')
    a=p.parse_args()
    # Write progress to disk AND the active console; users must never wait in a black window.
    a.output.mkdir(parents=True,exist_ok=True)
    logfile=(a.output/'NBEM_05_PROGRESS.log').open('a',encoding='utf-8',buffering=1)
    class Tee:
        def __init__(self,original,log):self.original=original;self.log=log
        def write(self,text):self.original.write(text);self.original.flush();self.log.write(text);self.log.flush()
        def flush(self):self.original.flush();self.log.flush()
    sys.stdout=Tee(sys.stdout,logfile)
    sys.stderr=Tee(sys.stderr,logfile)
    print('=== VALIDATION START',datetime.now().astimezone().isoformat(),'===',flush=True)
    try:
        sys.exit(run([i.resolve() for i in a.input],a.data_root.resolve(),a.output.resolve(),SEEDS5 if a.seeds=='5' else ALL20,
                     max(1,a.progress_every),a.allow_partial))
    except KeyboardInterrupt:
        print('INTERRUPTED without touching input JSON',flush=True);sys.exit(130)
    except Exception as e:
        print('FAILED:',str(e),file=sys.stderr,flush=True);sys.exit(2)
