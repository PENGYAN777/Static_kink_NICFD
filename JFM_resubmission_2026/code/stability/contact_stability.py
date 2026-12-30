#!/usr/bin/env python3
"""Local KHI diagnostic for the downstream contact of the both-rarefaction kink."""
import sys, json, csv, numpy as np
sys.path.append('../compound/code')
from fast_waves import E, hugoniot_roots_fast
from scipy.optimize import least_squares

FLUID='D6'; T=641.3993929793198; RHO=170.44724504671282; M=1.5

def root(eos,v1,T,Mx,v):
    try:
        rr=[r for r in hugoniot_roots_fast(eos,v1,T,Mx,v) if r['admissible']]
    except Exception:
        return None
    return rr[0] if len(rr)==1 else None

def solve(eos,v1,T,M,s,v0):
    def res(x):
        a=root(eos,v1,T,M-s,x[0]); b=root(eos,v1,T,M+s,x[1])
        if a is None or b is None: return np.array([1e3,1e3])
        return np.array([a['p2']-b['p2'],a['theta']-b['theta']])
    sol=least_squares(res,[v0*v1,v0*v1],xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=200)
    return sol

def khi_growth(Mrel):
    x=np.sqrt(1+4*Mrel*Mrel)-(1+Mrel*Mrel)
    return np.sqrt(x) if x>=0 else np.nan

if __name__=='__main__':
    eos=E(FLUID); v1=1/RHO; a1=eos.a(v1,T); p1=eos.p(v1,T)
    rows=[]
    for s,v0 in [(0.2,1.1076530476981339),(0.28,1.0210971963740667)]:
        sol=solve(eos,v1,T,M,s,v0)
        r=root(eos,v1,T,M-s,sol.x[0]); l=root(eos,v1,T,M+s,sol.x[1])
        Vr=np.hypot(r['un2'],r['ut']); Vl=np.hypot(l['un2'],l['ut'])
        ad=eos.a(r['v2'],r['T2'])
        Mrel=abs(Vr-Vl)/(2*ad)
        g=khi_growth(Mrel)
        rows.append(dict(s=s,v_over_v1=sol.x[0]/v1,V2=Vr,V3=Vl,a_down=ad,M_contact=Mrel,gamma_over_ka=g,cost=float(sol.cost)))
        print(rows[-1])
    with open('data/contact_khi.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump(rows,open('data/contact_khi.json','w'),indent=2)
