"""Auditable experimental repairs, NOT a reproduction of original NBEM/AutoTFS.

Published result claims must be based on subsequent, completed real-data runs.
The archived implementation is imported as `legacy` by the runner; its bytes are unchanged.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import mutual_info_score
from sklearn.naive_bayes import CategoricalNB
from sklearn.neural_network import MLPClassifier


def _one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=np.float32)
    except TypeError:  # older sklearn
        return OneHotEncoder(handle_unknown='ignore', sparse=True, dtype=np.float32)


class RepairedPreprocessor:
    """Legacy NB representation plus train-only sparse one-hot MLP representation.

    Boolean and numeric columns use prior preprocessing; nominal columns are
    one-hot encoded instead of imposing arbitrary ordinal distances on MLP.
    Group detection uses training X only (no class labels).
    """
    def __init__(self, legacy_module, n_bins=5, max_mlp_features=100000):
        self.legacy = legacy_module
        self.n_bins = int(n_bins)
        self.max_mlp_features = int(max_mlp_features)

    def fit(self, df, target):
        self.target = target
        self.base = self.legacy.NBEMPreprocessor(n_bins=self.n_bins).fit(df, target)
        self.cat_cols = list(self.base.cat_cols)
        self.cat_hot = None
        if self.cat_cols:
            raw = self.legacy.string_frame_preserve_missing(df[self.cat_cols])
            self.cat_hot = _one_hot_encoder().fit(self.base.cat_imp.transform(raw))
        return self

    def transform(self, df):
        d = self.base.transform(df)
        arr = []
        if d['X_bool'].shape[1]:
            arr.append(sparse.csr_matrix(d['X_bool'].astype(np.float32)))
        if self.cat_hot is not None:
            raw = self.legacy.string_frame_preserve_missing(df[self.cat_cols])
            arr.append(self.cat_hot.transform(self.base.cat_imp.transform(raw)).tocsr())
        if d['X_num'].shape[1]:
            arr.append(sparse.csr_matrix(d['X_num'].astype(np.float32)))
        d['X_mlp'] = sparse.hstack(arr, format='csr', dtype=np.float32) if arr else sparse.csr_matrix((len(df),1),dtype=np.float32)
        if d['X_mlp'].shape[1] > self.max_mlp_features:
            raise MemoryError('One-hot dimension exceeds predeclared limit; do not silently truncate. Limit: %s, observed: %s' % (self.max_mlp_features,d['X_mlp'].shape[1]))
        d['mlp_feature_count'] = int(d['X_mlp'].shape[1])
        return d


class StableMIPairNB:
    """Train-only, permutation-invariant categorical interaction screening.

    Candidate features are screened by MI(feature, y). Pair score =
    MI((Xi,Xj),y) - max(MI(Xi,y), MI(Xj,y)); empirical synergy proxy,
    NOT a consistency guarantee or a causal interaction estimator.
    Pair values observed on training are mapped to dense codes; unseen pair=0.
    The training subset used for screening is fixed by seed and logged.
    """
    def __init__(self, legacy_module, *, max_interactions=10, max_candidates=24,
                 screening_rows=4000, alpha=1.0, random_state=42):
        self.legacy=legacy_module
        self.max_interactions=int(max_interactions)
        self.max_candidates=int(max_candidates)
        self.screening_rows=int(screening_rows)
        self.alpha=float(alpha)
        self.random_state=int(random_state)

    def fit(self, X, y):
        X=np.asarray(X,dtype=np.int64)
        y=np.asarray(y)
        if X.ndim != 2 or len(X)!=len(y) or len(y)==0 or np.min(X)<0:
            raise ValueError('Expected non-negative discrete X and aligned nonempty labels')
        rng=np.random.RandomState(self.random_state)
        ix=(np.sort(rng.choice(len(y), self.screening_rows, replace=False)) if len(y)>self.screening_rows else np.arange(len(y)))
        xs,ys=X[ix],y[ix]
        self.screened_n_=len(ix)
        valid=np.array([j for j in range(X.shape[1]) if len(np.unique(xs[:,j]))>1],dtype=int)
        if len(valid)>self.max_candidates:
            mi=mutual_info_classif(xs[:,valid],ys,discrete_features=True,random_state=self.random_state)
            order=np.lexsort((valid,-mi))
            valid=valid[order[:self.max_candidates]]
        self.selected_features_=valid
        singleton={int(j):float(mutual_info_score(xs[:,j],ys)) for j in valid}
        scores=[]
        for a, i in enumerate(valid):
            for j in valid[a+1:]:
                _, joint = np.unique(xs[:,[i,j]], axis=0, return_inverse=True)
                gain=float(mutual_info_score(joint,ys)-max(singleton[int(i)],singleton[int(j)]))
                if gain>1e-10:
                    scores.append((gain,int(i),int(j)))
        scores.sort(key=lambda t:(-t[0],t[1],t[2]))
        self.pairs_=[(i,j) for _,i,j in scores[:self.max_interactions]]
        self.pair_scores_=[float(s) for s,_,_ in scores[:self.max_interactions]]
        self.pair_maps_=[]
        for i,j in self.pairs_:
            keys=np.unique(X[:,[i,j]],axis=0)
            self.pair_maps_.append({(int(a),int(b)):k+1 for k,(a,b) in enumerate(keys)})
        self.base_=self.legacy.WeightedCategoricalNB(alpha=self.alpha,random_state=self.random_state)
        self.base_.fit(self.transform(X),y)
        self.classes_=self.base_.classes_
        return self

    def transform(self, X):
        X=np.asarray(X,dtype=np.int64)
        inter=[]
        for (i,j),mapping in zip(self.pairs_,self.pair_maps_):
            vals=np.fromiter((mapping.get((int(a),int(b)),0) for a,b in X[:,[i,j]]),dtype=np.int32,count=len(X))
            inter.append(vals.reshape(-1,1))
        return np.hstack([X]+inter) if inter else X

    def predict_proba(self,X):
        return self.base_.predict_proba(self.transform(X))


class GroupSafeMLP:
    """No hidden row-wise validation split: train-loss-based stopping only.

    This avoids claiming group-safe internal early stopping without a group-aware
    validation facility. External nested OOF splits still control evaluation.
    """
    def __init__(self, *, hidden=(128,64), max_iter=300, seed=42):
        self.hidden=tuple(hidden);self.max_iter=int(max_iter);self.seed=int(seed)

    def fit(self,X,y):
        self.model_=MLPClassifier(hidden_layer_sizes=self.hidden,activation='relu',
            solver='adam',alpha=1e-4,batch_size='auto',learning_rate='constant',
            learning_rate_init=1e-3,max_iter=self.max_iter,early_stopping=False,
            n_iter_no_change=20,random_state=self.seed)
        self.model_.fit(X,y)
        self.classes_=self.model_.classes_
        return self

    def predict_proba(self,X):
        return self.model_.predict_proba(X)


def probability_diagnostics(y,p,n_bins=10):
    """Multiclass log loss, total Brier, confidence ECE on a HELD-OUT fold."""
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    if p.ndim!=2 or len(p)!=len(y) or not len(y):raise ValueError('Bad probability shape')
    if (y<0).any() or (y>=p.shape[1]).any():raise ValueError('Labels outside class universe')
    p=np.clip(p,1e-12,1.0);p=p/p.sum(axis=1,keepdims=True)
    ll=float(-np.log(p[np.arange(len(y)),y]).mean())
    onehot=np.eye(p.shape[1],dtype=float)[y]
    brier=float(np.square(p-onehot).sum(axis=1).mean())
    confidence=p.max(axis=1);acc=(p.argmax(axis=1)==y).astype(float)
    ece=0.0
    for k in range(n_bins):
        lo=k/n_bins;hi=(k+1)/n_bins
        mask=(confidence>=lo)&(confidence<hi if k<n_bins-1 else confidence<=hi)
        if mask.any():ece+=float(mask.mean()*abs(acc[mask].mean()-confidence[mask].mean()))
    return {'log_loss':ll,'brier_multiclass':brier,'ece_10bins':ece}

VARIANT_KEYS={
  'hybrid_corrected':('dependency','adaptive_nb','mlp'),
  'matched_no_type_proxy':('dependency','pooled_nb','mlp'),
  'generic_stack':('pooled_nb','weighted_nb','mlp'),
  'no_dependency':('adaptive_nb','mlp'),
  'no_adaptive':('dependency','mlp'),
  'no_mlp':('dependency','adaptive_nb'),
}
BRANCH_MODE={'dependency':'X_disc','adaptive_nb':'data','mlp':'X_mlp',
             'pooled_nb':'X_disc','weighted_nb':'X_disc'}


def fit_branch_pool(variants,data,y,seed,mlp_iter,legacy_module):
    """Fit each distinct branch ONCE per training split; recycle for matched variants."""
    names=set(k for v in variants for k in VARIANT_KEYS[v])
    pool={}
    if 'dependency' in names:
        pool['dependency']=StableMIPairNB(legacy_module,max_interactions=10,random_state=seed).fit(data['X_disc'],y)
    if 'adaptive_nb' in names:
        pool['adaptive_nb']=legacy_module.AdaptiveWeightedNBEM(temperature=1.0,lambda_entropy=0.5).fit(data,y)
    if 'mlp' in names:
        pool['mlp']=GroupSafeMLP(max_iter=mlp_iter,seed=seed).fit(data['X_mlp'],y)
    if 'pooled_nb' in names:
        pool['pooled_nb']=CategoricalNB(alpha=1.0).fit(data['X_disc'],y)
    if 'weighted_nb' in names:
        pool['weighted_nb']=legacy_module.WeightedCategoricalNB(random_state=seed).fit(data['X_disc'],y)
    return pool


def pooled_probabilities(pool,data,classes,legacy_module):
    out={}
    for name,model in pool.items():
        mode=BRANCH_MODE[name]
        p=model.predict_proba(data if mode=='data' else data[mode])
        out[name]=legacy_module.align_proba(p,model.classes_,classes)
        if (not np.isfinite(out[name]).all() or (out[name]<-1e-12).any() or
                not np.allclose(out[name].sum(axis=1),1.0,atol=1e-6)):
            raise AssertionError('Invalid posterior from '+name)
    return out


def make_meta_matrix(prob_dict,variant):
    return np.hstack([prob_dict[k] for k in VARIANT_KEYS[variant]])
