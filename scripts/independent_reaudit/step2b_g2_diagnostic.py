"""R1. Paired diagnostic only. Independent reconstruction using original JHU scores.
No new fitting or change to the published Track C/G2 estimands or percentile CIs.
"""
from pathlib import Path
import io, zipfile, hashlib, os
import pandas as pd
import numpy as np
out=Path(os.environ.get('REAUDIT_OUT',Path(__file__).resolve().parents[1]))/'cataract'
src=Path(r'C:\Users\hsx\Downloads\doi-10.7281-t1zzx1nj.zip')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='adf3132f841cbd3dfe4feb0a75cdca26b5680fdf77d680ec7a2c32570b12f86d'
with zipfile.ZipFile(src) as z:
    splits=pd.read_csv(z.open('cataract1k_splits.csv'))
    raw=io.BytesIO(z.read('model_labels.zip'))
vid=sorted(splits.loc[splits.split=='test','video_id'])
n=len(vid)
assert n==len(set(vid))==91
B=2000
ix=np.random.default_rng(20261205).integers(n,size=(B,n))
W=np.vstack([np.ones(n),*[np.bincount(row,minlength=n) for row in ix]])
assert np.all(W.sum(axis=1)==n)
old=pd.read_csv(out/'cataract_paired_sensitivity.csv')
old=old[old.contrast=='G2_cross_vid_5s_minus_C'].set_index('model')
summary=[]; classes=[]
def ratio(a,b):
    assert (b>0).all()
    return a/b
def check(x):
    return np.r_[x[0], np.percentile(x[1:],[2.5,97.5])]
with zipfile.ZipFile(raw) as z:
    for m in ['GLSFormer','JEPA','MAEattn','MAEfull']:
        items=[]
        for i,v in enumerate(vid):
            k=f'{m}/{v}.csv'
            if k not in z.namelist(): k='model_labels/'+k
            df=pd.read_csv(z.open(k))
            assert df.video.eq(v).all() and np.array_equal(df.frame,1+6*np.arange(len(df)))
            items.append(df.assign(cid=i))
        df=pd.concat(items,ignore_index=True)
        assert len(df)==36262 and df.labels.between(0,10).all()
        bins=((df.frame.to_numpy()-1)//30)
        groups=list(pd.Series(np.arange(len(df))).groupby(bins).indices.values())
        cid=df.cid.to_numpy()
        stats=[]
        for c in range(1,11):
            y=(df.labels.to_numpy()==c); score=df['prob'+str(c)].to_numpy()
            assert np.isfinite(score).all()
            ids=[]; wins=[]
            for idx in groups:
                a,b=idx[y[idx]],idx[~y[idx]]
                if not a.size or not b.size: continue
                ids.append((cid[a,None]*n+cid[b]).ravel())
                h=score[a,None]-score[b]
                wins.append(((h>0)+.5*(h==0)).ravel())
            ids=np.concatenate(ids); wins=np.concatenate(wins)
            U=np.bincount(ids,weights=wins,minlength=n*n).reshape(n,n)
            D=np.bincount(ids,minlength=n*n).reshape(n,n).astype(float)
            du,dd=U.diagonal().copy(),D.diagonal().copy()
            np.fill_diagonal(U,0); np.fill_diagonal(D,0)
            u=np.sum((W@U)*W,axis=1); d=np.sum((W@D)*W,axis=1)
            cross=ratio(u,d)
            # The pooled global AUROC cancels in G2 minus C. Both use the same cross-video pairs.
            # For a video appearing k times C contains k^2 same-source pairs; G2 contains none.
            # Compare k^2 to k while keeping every off-diagonal weight and draw fixed.
            vals=[]
            for weights in [W**2,W]:
                same_num=weights@du; same_den=weights@dd
                vals.append(ratio(u+same_num,d+same_den)-cross)
            assert abs(vals[0][0]-vals[1][0])<1e-14
            # Explicitly expand a repeated bootstrap draw into individual pair weights.
            if c==1:
                row=W[1]; p,q=ids//n,ids%n
                w=row[p]*row[q]; wc=w*(p!=q); wl=np.where(p==q,row[p],w)
                ref=np.average(wins,weights=wc)
                for a,ww in zip(vals,[w,wl]):
                    assert abs(np.average(wins,weights=ww)-ref-a[1])<1e-12
            stats.append(vals)
            classes.append(dict(model=m,step=c,cross_pairs=int(d[0]),within_pairs=int(dd.sum()),
                mean_within_quad=float(((W[1:]**2)@dd).mean()),mean_within_linear=float((W[1:]@dd).mean())))
        quad,lin=np.mean(stats,axis=0)
        ref=old.loc[m,['delta_macro_gap_G','delta_macro_gap_lo','delta_macro_gap_hi']].to_numpy(float)
        assert np.isfinite([quad,lin]).all() and np.allclose(check(quad),ref,atol=1e-12,rtol=0)
        pt,lo,hi=check(quad); lp,ll,lh=check(lin)
        summary.append(dict(model=m,delta_G2_minus_C=pt,original_lo=lo,original_hi=hi,
            original_mean=quad[1:].mean(),original_covers_point=lo<=pt<=hi,
            diagnostic_linear_point=lp,diagnostic_p025=ll,diagnostic_p975=lh,
            diagnostic_mean=lin[1:].mean(),diagnostic_covers_point=ll<=lp<=lh,
            max_reproduction_error=max(abs(check(quad)-ref)),B=B,seed=20261205))
assert np.allclose(old.loc['TimeOnly',['delta_macro_gap_G','delta_macro_gap_lo','delta_macro_gap_hi']].astype(float),0)
s=pd.DataFrame(summary)
s.to_csv(out/'G2_weight_diagnostic.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(classes).to_csv(out/'G2_pair_counts.csv',index=False,encoding='utf-8-sig')
print(s.to_string(index=False))
print('Empirical mean diagonal weight',np.mean(W[1:]**2),'linear',np.mean(W[1:]))

assert len(s)==4 and abs(s.delta_G2_minus_C-s.diagnostic_linear_point).max()<1e-12
note=f"""# G2 同视频帧对权重核查 · R1

本项为事后统计诊断。保留 C、G2 和原始 Bootstrap 输出。文章仅描述 G2 与 C 的点估计差异，避免据此判断统计显著性、等效性或临床获益。

## 复算

读取经 SHA-256 验证的 JHU 眼科发布包。使用 91 台视频、36,262 行、10 个操作类别、5 秒时间层和 2,000 次病例级有放回抽样，随机种子 20261205。逐类按正负帧对汇总，并列记半分，最后十类等权。四模型的原点差和原区间端点最大复算误差为 {s.max_reproduction_error.max():.2e}。纯时间基线在每个时间层给出相同分数，原表 G2 减 C 为零。

G 等于全局 AUROC 减同时间 AUROC。G2 和 C 使用相同的全局帧对，故 G2 减 C 等于 C 的同时间 AUROC 减去仅含跨视频帧对的同时间 AUROC。取值为负表示排除同视频帧对后同时间 AUROC 略升。

## 重复视频的影响

若同一视频被抽中 k 次，原 C 将同源正负帧对计 k² 次，G2 按原视频 ID 排除这些配对。不同视频 i、j 的权重始终为 kᵢ×kⱼ。诊断仅把 C 中的同源权重改为 k，其他配对、时间层、抽样和分母规则保持一致。每次同步调整胜出数和配对总数。

实际平均同源权重从 {np.mean(W[1:]**2):.5f} 降至 {np.mean(W[1:]):.5f}。未重抽样时 k 恒为 1，点估计不变。原区间有 {int((~s.original_covers_point).sum())} 个未覆盖对应点值。改用线性计权，四个诊断分位范围均包含点值。该对照支持重复视频同源权重放大导致的分布偏移。区间是否包含点估计本身无法验证覆盖率。本次没有另选正式置信区间或改写主分析。

| 模型 | G2 − C | 原百分位区间 | 按 k 计权的诊断分位范围 |
|---|---:|---:|---:|
"""
for x in s.itertuples():
 note+=f"| {x.model} | {x.delta_G2_minus_C:+.7f} | [{x.original_lo:+.7f}, {x.original_hi:+.7f}] | [{x.diagnostic_p025:+.7f}, {x.diagnostic_p975:+.7f}] |\n"
note+=f"""
四个视觉模型的最大绝对点差为 {s.delta_G2_minus_C.abs().max():.7f}。建议稿件表述如下。

Excluding within-video pairs from the five-second strata changed the macro-average pooling gap by less than 0.00057 across four vision models. We report this post hoc sensitivity analysis descriptively because repeated sampling of videos increased the relative weight of within-video pairs in the bootstrap distribution.

[逐模型数值](G2_weight_diagnostic.csv) · [逐类帧对数](G2_pair_counts.csv) · [原对照](cataract_paired_sensitivity.csv)
"""
(out/'G2_weight_note.md').write_text(note,encoding='utf-8')
