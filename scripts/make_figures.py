#!/usr/bin/env python3
"""Create descriptive figures from ORIGINAL, server-computed statistical CSVs.
No training or synthetic data; all plot source values are stored in results/summary.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
LABEL={
 'hybrid_corrected':'Corrected Hybrid NBEM','matched_no_type_proxy':'No-type proxy',
 'generic_stack':'Generic stacking','no_dependency':'Without dependency',
 'no_adaptive':'Without adaptive branch','no_mlp':'Without MLP',
 'nbem_prop':'NBEM-prop','random_forest':'Random Forest'}


def generate(summary:Path, output:Path):
    a=pd.read_csv(summary/'overall_equal_dataset_means.csv')
    ds=pd.read_csv(summary/'per_dataset_equal_weight.csv')
    stats=pd.read_csv(summary/'paired_wilcoxon_holm.csv')
    assert len(a)==8 and len(ds)==160 and len(stats)==14,'Unexpected result tables'
    output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
    ordered=a.sort_values('f1_weighted')
    yy=np.arange(len(ordered));h=0.36
    fig,ax=plt.subplots(figsize=(10.3,5.2))
    ax.barh(yy+h/2,ordered.f1_weighted,height=h,label='Weighted-F1')
    ax.barh(yy-h/2,ordered.f1_macro,height=h,label='Macro-F1',alpha=0.65)
    ax.set_yticks(yy,[LABEL[x] for x in ordered.model]);ax.set_xlim(0,1)
    ax.set_xlabel('Dataset-equal-weighted mean across 20 datasets and 5 seeds')
    ax.legend(loc='lower right');ax.grid(axis='x',alpha=.22);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(output/'figure_01_overall_f1.png');plt.close(fig)
    stat=stats[stats.metric=='f1_weighted'].copy().sort_values('mean_delta_a_minus_b')
    fig,ax=plt.subplots(figsize=(10.4,4.8))
    x=stat.mean_delta_a_minus_b.to_numpy()
    low=stat.bootstrap95_low.to_numpy();high=stat.bootstrap95_high.to_numpy()
    error=np.vstack([x-low,high-x])
    ax.errorbar(x,np.arange(len(x)),xerr=error,fmt='o',capsize=4)
    ax.axvline(0,color='#666',linewidth=1)
    ax.set_yticks(np.arange(len(x)),[LABEL[z] for z in stat.model_b])
    ax.set_xlabel('Hybrid minus comparator: weighted-F1 (mean over 20 datasets)')
    ax.set_title('Paired differences; 95% bootstrap intervals (descriptive)')
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(output/'figure_02_paired_differences.png');plt.close(fig)
    piv=ds.pivot(index='dataset',columns='model',values='f1_weighted')
    delta=(piv['hybrid_corrected']-piv['nbem_prop']).sort_values()
    fig,ax=plt.subplots(figsize=(10.2,6.5))
    ax.barh(np.arange(len(delta)),delta.values)
    ax.set_yticks(np.arange(len(delta)),list(delta.index),fontsize=8)
    ax.axvline(0,color='#555',linewidth=1)
    ax.set_xlabel('Hybrid minus NBEM-prop weighted-F1 (dataset-level average)')
    ax.set_title('Performance difference by dataset; no pooling of folds as independent observations')
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(output/'figure_03_per_dataset_vs_nbem_prop.png');plt.close(fig)
    print('CREATED: three figures directly from saved actual-result CSVs in',output)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--summary',type=Path,default=ROOT/'results'/'summary')
    p.add_argument('--output',type=Path,default=ROOT/'results'/'figures')
    a=p.parse_args();generate(a.summary,a.output)
