#!/usr/bin/env python3
import sys, csv, numpy as np
sys.path.append('../compound/code'); sys.path.append('code')
from fast_waves import E, hugoniot_roots_fast
from contact_khi_general import growth
from scipy.optimize import least_squares

FLUID='D6'; T=641.3993929793198; RHO=170.44724504671282; M=1.5

def root(eos,v1,T,Mx,v):
    try: rr=[r for r in hugoniot_roots_fast(eos,v1,T,Mx,v) if r['admissible']]
    except Exception: return None
    return rr[0] if len(rr)==1 else None

def solve(eos,v1,T,M,s,v0):
    def res(x):
        a=root(eos,v1,T,M-s,x[0]); b=root(eos,v1,T,M+s,x[1])
        if a is None or b is None: return np.array([1e3,1e3])
        return np.array([a['p2']-b['p2'],a['theta']-b['theta']])
    sol=least_squares(res,[v0*v1,v0*v1],xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=200)
    return sol

if __name__=='__main__':
    eos=E(FLUID); v1=1/RHO; p1=eos.p(v1,T)
    # ascending from s=0.01 to 0.28, use previous v as seed
    vseed=1.2000; rows=[]
    for s in [0.01,0.02,0.05,0.10,0.15,0.20,0.28]:
        sol=solve(eos,v1,T,M,s,vseed); vseed=sol.x[0]/v1
        r=root(eos,v1,T,M-s,sol.x[0]); l=root(eos,v1,T,M+s,sol.x[1])
        V2=np.hypot(r['un2'],r['ut']); V3=np.hypot(l['un2'],l['ut'])
        rho2=1/r['v2']; rho3=1/l['v2']; c2=eos.a(r['v2'],r['T2']); c3=eos.a(l['v2'],l['T2'])
        w,resid,ok=growth(V2,V3,rho2,rho3,c2,c3)
        rows.append((s,sol.x[0]/v1,r['p2']/p1,r['theta'],V2,V3,rho2,rho3,c2,c3,w.imag,ok,float(sol.cost)))
        print(rows[-1])
    with open('data/contact_scan_s.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['s','v_over_v1','p_over_p1','theta','V2','V3','rho2','rho3','c2','c3','gamma_k1','ok','cost']); w.writerows(rows)
