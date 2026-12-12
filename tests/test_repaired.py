import importlib.util, sys, unittest, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

P=Path(__file__).resolve().parents[1]/'code'
sys.path.insert(0,str(P))
import repaired_models as rm
from run_stage1_compat import inner_splits
spec=importlib.util.spec_from_file_location('legacy_test',P/'nbem_article_experiments_v4_EXACT_USED.py')
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
warnings.filterwarnings('ignore',category=ConvergenceWarning)

class Tests(unittest.TestCase):
    def frame(self,n=60):
        rng=np.random.RandomState(71)
        return pd.DataFrame({'nominal':np.resize(np.array(['red','blue','green','orange']),n),
            'num':rng.normal(size=n),'flag':np.resize([0,1],n),
            'y':np.resize([0,1,0,1,1],n)})

    def test_sparse_ohe_not_ordinal(self):
        f=self.frame()
        p=rm.RepairedPreprocessor(old,5).fit(f,'y')
        d=p.transform(f)
        self.assertEqual(d['X_mlp'].shape[0],len(f))
        self.assertEqual(d['X_mlp'].shape[1],1+4+1)
        self.assertLess(d['X_mlp'].nnz,len(f)*6)
        self.assertEqual(d['X_cat'].shape[1],1)

    def test_heldout_unseen_nominal(self):
        f=self.frame();p=rm.RepairedPreprocessor(old,5).fit(f,'y')
        new=f.iloc[:2].copy();new['nominal']='UNSEEN'
        got=p.transform(new)['X_mlp'].toarray()
        self.assertTrue(np.isfinite(got).all())
        self.assertTrue(np.all(got[:,1:5]==0))

    def test_pair_selection_invariant_to_category_codes(self):
        rng=np.random.RandomState(4);n=240
        X=rng.randint(0,3,size=(n,5));y=((X[:,0]==X[:,1])|(X[:,2]==2)).astype(int)
        a=rm.StableMIPairNB(old,max_interactions=3,max_candidates=5,screening_rows=240,random_state=5).fit(X,y)
        X2=X.copy(); X2[:,0]=np.array([2,0,1])[X2[:,0]];X2[:,1]=np.array([1,2,0])[X2[:,1]]
        b=rm.StableMIPairNB(old,max_interactions=3,max_candidates=5,screening_rows=240,random_state=5).fit(X2,y)
        self.assertEqual(a.pairs_,b.pairs_)
        np.testing.assert_allclose(a.pair_scores_,b.pair_scores_,atol=1e-9)

    def test_group_nonoverlap(self):
        groups=np.repeat(np.arange(30),2)
        y=np.tile([0,1],30)
        splits,_=inner_splits(y,42,groups,3)
        self.assertEqual(sorted(int(i) for _,v in splits for i in v),list(range(60)))
        for tr,va in splits:self.assertFalse(set(groups[tr])&set(groups[va]))

    def test_rare_class_protected(self):
        y=np.array([0]*10+[1]*10+[2])
        splits,kind=inner_splits(y,42,None,3)
        self.assertIn('rare',kind)
        self.assertEqual(sum(len(v) for _,v in splits),21)

    def test_no_internal_random_mlp_validation(self):
        x=np.random.RandomState(5).normal(size=(60,4)); y=np.resize([0,1],60)
        mdl=rm.GroupSafeMLP(hidden=(8,4),max_iter=10,seed=3).fit(x,y)
        self.assertFalse(mdl.model_.early_stopping)
        self.assertEqual(mdl.model_.learning_rate,'constant')
        self.assertEqual(mdl.model_.solver,'adam')
        self.assertEqual(len(mdl.predict_proba(x)),len(y))

    def test_prob_diagnostics_nonfiction(self):
        y=np.array([0,1,0,1]);p=np.array([[.8,.2],[.2,.8],[.9,.1],[.1,.9]])
        ans=rm.probability_diagnostics(y,p)
        self.assertGreater(ans['log_loss'],0)
        self.assertGreaterEqual(ans['ece_10bins'],0)
        self.assertLess(ans['ece_10bins'],1)
        self.assertGreater(ans['brier_multiclass'],0)

    def test_ablations_share_branch_layout(self):
        f=self.frame(60);y=f['y'].to_numpy()
        p=rm.RepairedPreprocessor(old).fit(f,'y');data=p.transform(f)
        variants=['hybrid_corrected','matched_no_type_proxy','generic_stack','no_dependency','no_adaptive','no_mlp']
        pool=rm.fit_branch_pool(variants,data,y,21,10,old)
        self.assertEqual(set(pool),{'dependency','adaptive_nb','pooled_nb','weighted_nb','mlp'})
        out=rm.pooled_probabilities(pool,data,np.array([0,1]),old)
        for v in variants:
            a=rm.make_meta_matrix(out,v)
            self.assertEqual(a.shape,(60,len(rm.VARIANT_KEYS[v])*2))

if __name__=='__main__':unittest.main()
