#!/usr/bin/env python3
import sys, time, pandas as pd
sys.path.append('code')
from fast_waves import E,left_curve_fast,right_curve_fast
from find_w4b_intersections import seg_intersections
cases=[('D5',613.0985428262387,162.8188677891653,0.30,0.42),('D6',641.3993929793198,170.44724504671282,0.24,0.38)]
rows=[]; t0=time.time()
for fluid,T,rho,lo,hi in cases:
    eos=E(fluid); v1=1/rho
    for s in [round(x,3) for x in __import__('numpy').arange(lo,hi+1e-9,0.01)]:
        tp,L=left_curve_fast(eos,v1,T,1.5+s); R=right_curve_fast(eos,v1,T,1.5-s)
        nh=0; hits=[]
        if L is not None and R is not None and len(L)>1 and len(R)>1:
            hits=seg_intersections(L[:,[0,1,2]],R[:,[0,1,2]]); nh=len(hits)
        rows.append((fluid,s,nh))
        print(fluid,s,nh,'t',round(time.time()-t0,1),flush=True)
pd.DataFrame(rows,columns=['fluid','s','nhits']).to_csv('data/compound_s_scan.csv',index=False)
print('saved',len(rows))
