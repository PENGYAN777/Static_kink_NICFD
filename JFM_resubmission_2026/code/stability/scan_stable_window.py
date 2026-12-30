#!/usr/bin/env python3
import sys, csv, numpy as np
sys.path.append('../compound/code'); sys.path.append('code')
from fast_waves import E, hugoniot_roots_fast
from scipy.optimize import least_squares

FLUID='D6'; T=641.3993929793198; RHO=170.44724504671282
eos=E(FLUID); v1=1/RHO

def root(Mx,v):
    try: rr=[r for r in hugoniot_roots_fast(eos,v1,T,Mx,v) if r['admissible']]
    except Exception: return None
    return rr[0] if len(rr)==1 else None

def solve(M,s,v0):
    def res(x):
        a=root(M-s,x[0]); b=root(M+s,x[1])
        if a is None or b is None: return np.array([1e3,1e3])
        return np.array([a['p2']-b['p2'],a['theta']-b['theta']])
    sol=least_squares(res,[v0*v1,v0*v1],xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=200)
    return sol

cases=[(1.5,np.arange(0.18,0.281,0.02),1.1),(1.6,np.arange(0.36,0.461,0.02),1.05),(1.7,np.arange(0.52,0.591,0.01),1.02)]
rows=[]
for M,ss,vseed in cases:
    for s in ss:
        sol=solve(M,s,vseed); vseed=sol.x[0]/v1
        r=root(M-s,sol.x[0]); l=root(M+s,sol.x[1])
        if r is None or l is None: continue
        V2=np.hypot(r['un2'],r['ut']); V3=np.hypot(l['un2'],l['ut'])
        c=eos.a(r['v2'],r['T2'])
        mc=(V2+V3)/(2*c)
        rows.append((M,float(s),float(mc),float(V2),float(V3),float(c),float(sol.cost)))
        print(M,s,mc,flush=True)
with open('data/stable_window.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['M','s','Mcontact','V2','V3','a_d','cost']); w.writerows(rows)
