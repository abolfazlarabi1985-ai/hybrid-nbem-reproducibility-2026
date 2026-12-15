#!/usr/bin/env python3
"""Regenerate ten-model figures from published original server CSV results."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
LABELS={
 'hybrid_corrected':'Corrected Hybrid NBEM',
 'matched_no_type_proxy':'Matched no-type proxy',
 'generic_stack':'Generic stacking',
 'no_dependency':'Without dependency',
 'no_adaptive':'Without adaptive branch',
 'no_mlp':'Without MLP',
 'nbem_prop':'NBEM-prop proxy',
 'random_forest':'Random Forest',
 'weighted_nb_standalone':'Weighted NB (standalone)',
 'adaptive_weighted_nbem_standalone':'Adaptive Weighted NBEM (standalone)',
}

def generate(summary,output):
    means=pd.read_csv(summary/'overall_equal_dataset_means.csv')
    pairs=pd.read_csv(summary/'paired_wilcoxon_holm.csv')
    assert len(means)==10 and len(pairs)==18 and set(means.model)==set(LABELS)
    output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':210})
    ordered=means.sort_values('f1_weighted')
    y=np.arange(len(ordered)); h=.34
    fig,ax=plt.subplots(figsize=(11,6.25))
    ax.barh(y+.18,ordered.f1_weighted,height=h,label='Weighted-F1')
    ax.barh(y-.18,ordered.f1_macro,height=h,label='Macro-F1',alpha=.64)
    ax.set_yticks(y,[LABELS[m] for m in ordered.model]);ax.set_xlim(0,1)
    ax.set_xlabel('Dataset-equal-weighted mean (20 datasets, 5 seeds)')
    ax.legend(loc='lower right');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(output/'figure_04_ten_model_f1.png');plt.close(fig)
    stat=pairs[pairs.metric=='f1_weighted'].sort_values('mean_delta_a_minus_b')
    x=stat.mean_delta_a_minus_b.to_numpy();low=stat.bootstrap95_low.to_numpy();hi=stat.bootstrap95_high.to_numpy()
    fig,ax=plt.subplots(figsize=(11,6.1))
    ax.errorbar(x,np.arange(len(x)),xerr=np.vstack([x-low,hi-x]),fmt='o',capsize=3)
    ax.axvline(0,color='gray',linewidth=1)
    ax.set_yticks(np.arange(len(x)),[LABELS[m] for m in stat.model_b])
    ax.set_xlabel('Corrected Hybrid NBEM minus comparator: Weighted-F1')
    ax.set_title('Paired dataset-level differences; descriptive 95% bootstrap intervals')
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(output/'figure_05_ten_model_paired_differences.png');plt.close(fig)
    print('PASS: regenerated two figures directly from ten-model CSVs')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--summary',type=Path,default=ROOT/'results/ten_model');p.add_argument('--output',type=Path,default=ROOT/'results/figures')
    a=p.parse_args();generate(a.summary,a.output)
