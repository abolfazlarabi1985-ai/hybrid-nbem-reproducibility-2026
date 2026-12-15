#!/usr/bin/env python3
"""Validate recorded ten-model numerical tables and two-run provenance (NO fitting).

Original 8-model tables remain in results/summary. Combined source tables are
copied unchanged from the server's independently validated ANALYSIS outputs.
"""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from validate_and_analyze_two import pair_rows

METRICS=['f1_weighted','f1_macro','accuracy','log_loss','brier_multiclass','ece_10bins']
NEW_MODELS={'weighted_nb_standalone','adaptive_weighted_nbem_standalone'}

def check():
    base=ROOT/'results/summary'
    added=ROOT/'results/ten_model'
    ds=pd.read_csv(added/'per_dataset_equal_weight.csv')
    seed=pd.read_csv(added/'per_dataset_seed_means.csv')
    overall=pd.read_csv(added/'overall_equal_dataset_means.csv')
    pairs=pd.read_csv(added/'paired_wilcoxon_holm.csv')
    exploratory=pd.read_csv(added/'exploratory_standalone_vs_nbem_prop.csv')
    old_ds=pd.read_csv(base/'per_dataset_equal_weight.csv')
    old_overall=pd.read_csv(base/'overall_equal_dataset_means.csv')
    old_status=json.loads((ROOT/'provenance/validation_report.json').read_text())
    new_status=json.loads((ROOT/'provenance/validation_report_additions.json').read_text())
    manifest=json.loads((ROOT/'provenance/run_manifest_additions.json').read_text())
    baseline=json.loads((ROOT/'provenance/run_manifest_public.json').read_text())
    runner_hash=sha256((ROOT/'code/run_two_standalone.py').read_bytes()).hexdigest()
    if (runner_hash!=manifest['new_runner_sha256'] or manifest['reference_scientific_source_hashes']!=baseline['sources']
           or manifest['reference_run_manifest_sha256']!=baseline['publication_metadata']['original_run_manifest_sha256']):
        raise AssertionError('Code and two experiment manifests disagree')
    if not (new_status['validation_success'] is True and new_status['all_model_fold_records_validated']==9550
            and new_status['original_fold_records_validated']==7640
            and new_status['new_standalone_fold_records_validated']==1910
            and new_status['datasets']==20 and len(new_status['models'])==10
            and old_status['no_errors'] is True):
        raise AssertionError('Unexpected original/new recorded run validation status')
    expected_models=set(old_overall['model'])|NEW_MODELS
    if (len(expected_models)!=10 or set(ds.model)!=expected_models or set(overall.model)!=expected_models
          or len(ds)!=200 or len(seed)!=1000 or len(overall)!=10 or len(pairs)!=18 or len(exploratory)!=4
          or ds['dataset'].nunique()!=20 or set(seed['seed'])!={13,21,42,87,123}
          or seed.duplicated(['dataset','model','seed']).any()
          or ds.duplicated(['dataset','model']).any()):
        raise AssertionError('Missing/duplicate models, datasets or seeds')
    def compare(a,b,keys,cols):
        a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index()
        if not a.index.equals(b.index):raise AssertionError('Summary row key mismatch: '+str(keys))
        for metric in cols:
            if not np.allclose(a[metric].to_numpy(),b[metric].to_numpy(),atol=1e-9,rtol=0):
                raise AssertionError('Summary metric mismatch: '+metric)
    compare(ds[ds.model.isin(set(old_overall.model))],old_ds,['dataset','model'],METRICS)
    compare(overall[overall.model.isin(set(old_overall.model))],old_overall,['model'],METRICS)
    seed_to_ds=seed.groupby(['dataset','model'],as_index=False)[METRICS].mean()
    compare(ds,seed_to_ds,['dataset','model'],METRICS)
    ds_to_overall=ds.groupby('model',as_index=False)[METRICS].mean()
    compare(overall,ds_to_overall,['model'],METRICS)
    expected_pairs=pair_rows(ds,[('hybrid_corrected',m) for m in overall.model if m!='hybrid_corrected'])
    pair_metrics=['mean_delta_a_minus_b','median_delta','p_raw','bootstrap95_low','bootstrap95_high','p_holm']
    compare(pairs,expected_pairs,['metric','model_a','model_b'],pair_metrics)
    for col in ['wins','losses','ties','datasets']:
        compare(pairs,expected_pairs,['metric','model_a','model_b'],[col])
    extra=pair_rows(ds,[('adaptive_weighted_nbem_standalone','nbem_prop'),('weighted_nb_standalone','nbem_prop')])
    compare(exploratory,extra,['metric','model_a','model_b'],pair_metrics+['wins','losses','ties','datasets'])
    print('PASS: original 8-model statistics are unchanged.')
    print('PASS: 1,000 seed/model/dataset and 200 dataset/model summary rows agree.')
    print('PASS: 10 model means, 18 Holm comparisons and 4 exploratory comparisons agree.')
    print('PASS: standalone runner and original recorded source provenance hashes agree.')
    print('NOTE: The 9,550 source-fold claims derive from the server validation reports. For independent raw-record checks restore both archive sets and run validate_and_analyze_two.py.')

if __name__=='__main__':
    try:check()
    except Exception as exc:
        print('FAIL:',exc,file=sys.stderr);sys.exit(2)
