import sys, csv, numpy as np
sys.path.append('../stability/code'); sys.path.append('../compound/code')
from fast_waves import E, hugoniot_roots_fast
from general_waves import fan_state
from find_w4b_intersections import seg_intersections

cases=[('D5',610.2620916152106,157.14204167296293),('D6',641.3993929793198,170.44724504671282)]
def shock_rows(eos,T,v1,Mx,n=140):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        try: rr=[r for r in hugoniot_roots_fast(eos,v1,T,Mx,v) if r['admissible']]
        except Exception: continue
        if len(rr)==1: rows.append((v,rr[0]['p2'],rr[0]['theta']))
    return np.array(rows) if rows else np.empty((0,3))
def fan_rows(eos,T,v1,Mx,n=160):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        r=fan_state(eos,v1,T,Mx,v,n=101)
        if r is not None and r['PM_min']*r['PM_max']>0: rows.append((v,r['p3'],r['theta']))
    return np.array(rows) if rows else np.empty((0,3))
rows=[]
for fluid,T,rho in cases:
    eos=E(fluid); v1=1/rho; p1=eos.p(v1,T)
    for s in [0.20,0.28]:
        scR=shock_rows(eos,T,v1,1.5-s); fcR=fan_rows(eos,T,v1,1.5-s)
        scL=shock_rows(eos,T,v1,1.5+s); fcL=fan_rows(eos,T,v1,1.5+s)
        for rn,A in [('shock',scR),('fan',fcR)]:
            for ln,B in [('shock',scL),('fan',fcL)]:
                hits=seg_intersections(A,B)
                if not hits: continue
                h=hits[0]
                rows.append((fluid,rn+'+'+ln,s,float(h[0]),float(h[1]/p1)))
                print(fluid,rn+'+'+ln,s,h[0],h[1]/p1)
with open('figures/fan_branch_data.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['fluid','kind','s','theta','p_over_p1']); w.writerows(rows)
print('saved')
