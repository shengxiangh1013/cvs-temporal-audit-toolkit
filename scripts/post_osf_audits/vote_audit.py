"""Exploratory exact-time C1 discrimination by frame-level rater agreement.
Run py -3.11 -B -X utf8 vote_audit.py. No new model fit or threshold selection.
"""
from pathlib import Path
import sys,os,hashlib,json
if not __debug__:raise RuntimeError('Enable assertions')
out=Path(__file__).resolve().parent
root=out.parent
prev=root/'closeout_20261213'
for item in (prev/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
    digest,fn=item.split('  ')
    assert hashlib.sha256((prev/fn).read_bytes()).hexdigest()==digest
sys.path.insert(0,str(prev))
os.environ['CVS_ROOT']=str(root)
import inputs as data
data.O=out
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
s=data.cohort('sages')
subgroups=data.rd(root/'results_warning_review_v1/run1/subgroup_generalization_guarded.csv')
data.check(Path(__file__));data.check(prev/'inputs.py')
r=s[['c1_rater1','c1_rater2','c1_rater3']].sum(axis=1)
assert (r.isin([0,3])==s.c1_unanimous).all()
assert (s.c1==r.ge(2)).all() and not s.duplicated(['case_id',data.T]).any()
cases=np.sort(s.case_id.unique())
assert len(cases)==300
draws=np.random.default_rng(20261205).integers(0,300,(2000,300))
w=np.vstack([np.ones(300),*[np.bincount(row,minlength=300) for row in draws]])
summary=[];support=[];diff=[]
def ci(v):
    assert np.isfinite(v).all()
    return [float(v[0]),*np.percentile(v[1:],[2.5,97.5])]
for model in data.models:
    mname={'DINOv2_Large':'DINOv2_Large_336'}.get(model,model)
    by={}
    for tag in [0,1]:
        d=s[s.c1_unanimous==tag].reset_index(drop=True)
        sel=subgroups[(subgroups.subgroup_var=='c1_unanimous')&(subgroups.subgroup_value.astype(str)==str(tag))&(subgroups.model==mname)]
        assert len(sel)==int(model not in ('EndoViT_IPW','EndoViT_GlobalWeight'))
        y=d.c1.to_numpy(int);z=d[model+'_c1_logit'].to_numpy()
        ix=np.searchsorted(cases,d.case_id)
        global_auc=roc_auc_score(y,z)
        if len(sel):
            ref=sel.iloc[0]
            assert pd.isna(ref.c1_same_time_auroc)
            assert len(d)==ref.n_frames and y.sum()==ref.c1_pos_frames and d.case_id.nunique()==ref.n_cases
            assert np.isclose(global_auc,ref.c1_global_auroc,atol=1e-10,rtol=0)
        # Independent direct enumeration of within-time positive-negative case pairs.
        u=np.zeros((300,300));den=np.zeros_like(u);supported=set();nt=0
        for t,idx in d.groupby(data.T).indices.items():
            pos=idx[y[idx]==1];neg=idx[y[idx]==0]
            if model==data.models[0]:support.append([tag,int(t),len(pos),len(neg),len(pos)*len(neg)])
            if not len(pos) or not len(neg):continue
            assert not set(ix[pos])&set(ix[neg])
            supported.update(ix[idx]);nt+=1
            mat=np.ix_(ix[pos],ix[neg]);delta=z[pos,None]-z[neg]
            u[mat]+=(delta>0)+0.5*(delta==0);den[mat]+=1
        auc=((w@u)*w).sum(axis=1)/((w@den)*w).sum(axis=1)
        # Recheck against a separate rank implementation on unweighted and expanded resamples.
        for b in (0,1,317):
            numer=0;total=0
            for idx in d.groupby(data.T).indices.values():
                j=np.repeat(idx,w[b,ix[idx]].astype(int))
                cnt=int(y[j].sum()*(len(j)-y[j].sum()))
                if cnt:numer+=cnt*roc_auc_score(y[j],z[j]);total+=cnt
            assert abs(auc[b]-numer/total)<1e-12
        by[tag]=auc
        summary.append([model,tag,len(d),int(y.sum()),d.case_id.nunique(),len(supported),nt,int(den.sum()),global_auc,*ci(auc)])
    diff.append([model,*ci(by[1]-by[0])])
for name,rows,cols in [
 ('same_time_by_vote.csv',summary,'model unanimous frames positive cases contributing_cases contributing_times pairs global_auroc same_time_auroc lo hi'),
 ('paired_difference.csv',diff,'model unanimous_minus_split lo hi'),
 ('stratum_support.csv',support,'unanimous seconds_before_clip positive negative pairs')]:
    result=pd.DataFrame(rows,columns=cols.split())
    data.save(name,result)
    if name!='stratum_support.csv':print(result.round(5).to_string(index=False))
data.save('receipt.json',dict(input_sha256=data.hashes,cohort='SAGES frozen predictions',classification='Exploratory post hoc by observed C1 frame vote. Not a reconstruction of the original development-quantile specification.',bootstrap='2000 paired draws over 300 procedures, seed 20261205. Strata and times retained within each procedure. Pair weighted, ties 0.5; 95% percentile interval. No multiplicity adjustment. Not evidence of a causal effect.',implementation_check='Reproduced the six existing subgroup global AUROC points and checked weighted U against sklearn for point and two bootstrap draws per model and stratum.'))
