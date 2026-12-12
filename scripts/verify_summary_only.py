#!/usr/bin/env python3
"""Recompute checks possible from PUBLIC summary CSVs; no fold-level claims."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'/'summary'
METRICS=('f1_weighted','f1_macro','accuracy','log_loss','brier_multiclass','ece_10bins')
PAIRS=('matched_no_type_proxy','generic_stack','no_dependency','no_adaptive','no_mlp','nbem_prop','random_forest')

def close(a,b):
    return bool(np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=1e-9,rtol=0,equal_nan=False))

def holm(vals):
    v=np.asarray(vals,dtype=float)
    result=np.empty(len(v)); last=0.
    for i,k in enumerate(np.argsort(v)):
        last=max(last,min(1.,(len(v)-i)*v[k]))
        result[k]=last
    return result

def run():
    manifest=json.loads((ROOT/'provenance'/'run_manifest_public.json').read_text(encoding='utf8'))
    for name,expected in manifest['sources'].items():
        p=ROOT/'code'/name
        assert p.is_file(), f'Missing actual-run scientific file: {p}'
        digest=sha256(p.read_bytes()).hexdigest()
        assert digest==expected, f'Scientific file does not match recorded run: {name}'
    ds=pd.read_csv(RES/'per_dataset_equal_weight.csv')
    means=pd.read_csv(RES/'overall_equal_dataset_means.csv')
    pairs=pd.read_csv(RES/'paired_wilcoxon_holm.csv')
    assert len(ds)==160 and ds['dataset'].nunique()==20 and ds['model'].nunique()==8
    assert not ds.duplicated(['dataset','model']).any() and len(means)==8 and len(pairs)==14
    expected_means=ds.groupby('model',as_index=True)[list(METRICS)].mean().sort_index()
    recorded_means=means.set_index('model').sort_index()
    assert list(expected_means.index)==list(recorded_means.index)
    for col in METRICS:
        assert close(expected_means[col],recorded_means[col]), f'Overall means disagree: {col}'
    for metric in ('f1_weighted','f1_macro'):
        pivot=ds.pivot(index='dataset',columns='model',values=metric)
        pvalues=[]
        for other in PAIRS:
            row=pairs[(pairs.metric==metric)&(pairs.model_a=='hybrid_corrected')&(pairs.model_b==other)]
            assert len(row)==1, f'Missing paired comparison {metric}/{other}'
            row=row.iloc[0]
            delta=(pivot['hybrid_corrected']-pivot[other]).to_numpy()
            assert len(delta)==20 and np.isfinite(delta).all()
            p=float(wilcoxon(delta).pvalue) if np.any(np.abs(delta)>1e-12) else 1.
            assert close([np.mean(delta),np.median(delta),p],
                         [row.mean_delta_a_minus_b,row.median_delta,row.p_raw]), f'Paired comparison mismatch: {metric}/{other}'
            assert (int((delta>1e-12).sum()),int((delta< -1e-12).sum()),int((abs(delta)<=1e-12).sum()))==(int(row.wins),int(row.losses),int(row.ties))
            rng=np.random.RandomState(1049)
            boots=np.mean(rng.choice(delta,size=(5000, len(delta)),replace=True),axis=1)
            assert close(np.quantile(boots,[.025,.975]),[row.bootstrap95_low,row.bootstrap95_high]), f'Bootstrap mismatch: {metric}/{other}'
            pvalues.append(p)
        corrected=holm(pvalues)
        for other,padj in zip(PAIRS,corrected):
            row=pairs[(pairs.metric==metric)&(pairs.model_b==other)].iloc[0]
            assert close([padj],[row.p_holm]),f'Holm correction mismatch: {metric}/{other}'
    report=json.loads((ROOT/'provenance'/'validation_report.json').read_text(encoding='utf8'))
    assert report['record_files']==report['validated_files']==report['expected_records']==7640
    assert report['no_errors'] is True and report['coverage_complete'] is True
    assert report['source_code_sha256']==manifest['sources']['run_repaired.py']
    print('PASS: five original scientific files match actual-run SHA-256.')
    print('PASS: 160 dataset/model summary rows, 8 overall rows and 14 paired comparisons agree.')
    print('PASS: paired Wilcoxon, bootstrap intervals and Holm corrections match saved CSVs.')
    print('NOTE: This script checks published summaries, not the raw fold predictions. Run audit_real_results.py after restoring assets.')
    print('NOTE: public summary checks do not establish original NBEM+AutoTFS equivalence.')

if __name__=='__main__':
    run()
