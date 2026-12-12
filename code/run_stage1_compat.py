"""Preserved verified OOF split logic (no original historic file is overwritten)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold,KFold,GroupKFold,StratifiedGroupKFold

def inner_splits(y,seed,groups,requested):
    y=np.asarray(y);groups=None if groups is None else np.asarray(groups)
    counts=pd.Series(y).value_counts()
    if len(counts)<2:raise ValueError('At least two classes required')
    smallest=int(counts.min())
    n=min(requested,smallest) if smallest>=2 else requested
    n=min(n,len(y))
    if groups is None:
        if smallest>=2:
            splits=list(StratifiedKFold(n_splits=n,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
            strategy='StratifiedKFold'
        else:
            splits=list(KFold(n_splits=n,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
            strategy='KFold_rare_class_fallback'
    else:
        n=min(n,len(np.unique(groups)))
        if n<2:raise ValueError('Too few distinct groups')
        if smallest>=2:
            try:
                splits=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups))
                strategy='StratifiedGroupKFold'
            except ValueError:
                splits=list(GroupKFold(n_splits=n).split(np.zeros(len(y)),y,groups))
                strategy='GroupKFold_fallback'
        else:
            splits=list(GroupKFold(n_splits=n).split(np.zeros(len(y)),y,groups))
            strategy='GroupKFold_rare_class_fallback'
    if len(splits)!=n:raise AssertionError('Unexpected split count')
    coverage=np.zeros(len(y),dtype=int)
    for tr,va in splits:
        if not len(tr) or not len(va) or set(tr).intersection(set(va)):
            raise AssertionError('Invalid OOF split')
        if groups is not None and set(groups[tr]).intersection(set(groups[va])):
            raise AssertionError('Group overlap in OOF split')
        if len(np.unique(y[tr]))<2:raise ValueError('Rare class leaves one training class; fail instead of leaking')
        coverage[va]+=1
    if not np.all(coverage==1):raise AssertionError('Each training row must have exactly one OOF prediction')
    return splits,strategy
