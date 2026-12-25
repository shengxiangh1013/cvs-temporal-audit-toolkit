"""Compare CSVs in an independent output directory to the R1 reference (read only)."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
a,b=[Path(x).resolve() for x in sys.argv[1:]]
if a==b or a in b.parents or b in a.parents: raise ValueError("Separate directories required")
skip={"最终交付清单.csv","rerun_comparison.csv"}
def listing(root):
    return {p.relative_to(root) for sub in ['.','cvs_audit','cataract']
            for p in (root/sub).glob('*.csv') if p.name not in skip}
import json
ra,rb=[json.loads((x/"acceptance_assertions.json").read_text(encoding="utf-8-sig")) for x in (a,b)]
if ra!=rb or ra["failed"] or not all(ra["checks"].values()): raise RuntimeError("Acceptance check difference")
print("Acceptance assertions JSON matches.")
A,B=listing(a),listing(b)
assert len(A)>=33 and len(B)>=33
rows=[]
for rel in sorted(A|B):
    status="IDENTICAL"; mx=0.
    if rel not in A or rel not in B:
        status="FILE_SET_DIFF"
    else:
        x,y=[pd.read_csv(root/rel) for root in (a,b)]
        if x.shape!=y.shape or not x.columns.equals(y.columns):
            status="SHAPE_DIFF"
        else:
            for k in x:
                if not x[k].isna().equals(y[k].isna()):
                    status="MISSINGNESS_DIFF"; break
                if all(pd.api.types.is_numeric_dtype(t[k]) for t in (x,y)):
                    u,w=[t[k].dropna().to_numpy(float) for t in (x,y)]
                    if not np.array_equal(np.isfinite(u),np.isfinite(w)) or not np.array_equal(u[~np.isfinite(u)],w[~np.isfinite(w)]):
                        status="NONFINITE_DIFF"; break
                    mask=np.isfinite(u)
                    mx=max(mx,float(np.max(np.abs(u[mask]-w[mask]),initial=0)))
                elif not x[k].equals(y[k]):
                    status="TEXT_DIFF"; break
            if status=="IDENTICAL" and mx>0: status="NUMERIC_TOL" if mx<1e-12 else "DIFF"
    rows.append((rel.as_posix(),status,mx))
d=pd.DataFrame(rows,columns=['file','status','max_abs_diff'])
d.to_csv(b/'rerun_comparison.csv',index=False,encoding='utf-8-sig')
print(d.status.value_counts().to_string())
bad=d[~d.status.isin(['IDENTICAL','NUMERIC_TOL'])]
if len(bad):
    print(bad.to_string()); sys.exit(1)
print('Compared',len(d),'CSVs to R1. No in-place writes to reference.')
