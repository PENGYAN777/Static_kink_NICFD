#!/usr/bin/env python3
import sys, numpy as np, time
sys.path.append('code')
from fast_waves import E, hugoniot_roots_fast
from general_waves import fan_state
from find_w4b_intersections import seg_intersections

def shock_rows(eos,v1,T,M,n=140):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        rr=[r for r in hugoniot_roots_fast(eos,v1,T,M,v) if r['admissible']]
        if len(rr)==1:
            r=rr[0]; rows.append((v,r['p2'],r['theta']))
    return np.array(rows) if rows else np.empty((0,3))

def fan_rows(eos,v1,T,M,n=160):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        r=fan_state(eos,v1,T,M,v,n=101)
        if r is not None and r['PM_min']*r['PM_max']>0:
            rows.append((v,r['p3'],r['theta']))
    return np.array(rows) if rows else np.empty((0,3))

def run(fluid,T,rho,M,s):
    eos=E(fluid); v1=1/rho; p1=eos.p(v1,T)
    scR=shock_rows(eos,v1,T,M-s); fcR=fan_rows(eos,v1,T,M-s)
    scL=shock_rows(eos,v1,T,M+s); fcL=fan_rows(eos,v1,T,M+s)
    print(fluid,'M',M,'s',s,'rows',len(scR),len(fcR),len(scL),len(fcL),flush=True)
    for rn,A in [('shock',scR),('fan',fcR)]:
        for ln,B in [('shock',scL),('fan',fcL)]:
            if len(A)<2 or len(B)<2: continue
            hits=seg_intersections(A,B)
            if hits:
                print(f' {rn}+{ln}: {len(hits)} hits')
                for h in hits[:3]: print(f'   th={h[0]:.6f} p/p1={h[1]/p1:.6f} vR={h[2]/v1:.5f} vL={h[3]/v1:.5f}')

if __name__=='__main__':
    cases=[('D6',641.3993929793198,170.44724504671282,[0.20,0.28]),('D5',613.0985428262387,162.8188677891653,[0.20,0.35])]
    for fluid,T,rho,ss in cases:
        for s in ss:
            t=time.time(); run(fluid,T,rho,1.5,s); print('time',round(time.time()-t,2),flush=True)
