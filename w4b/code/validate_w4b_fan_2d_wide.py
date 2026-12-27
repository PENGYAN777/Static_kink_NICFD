#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code"); sys.path.append("../../w3/code"); sys.path.append(".")
from scipy.optimize import least_squares
from eos_models import VdW
from general_waves import hugoniot_roots, fan_state
vw=VdW(cv=50.0); T=1.01*vw.Tc; v1=1.2*vw.vc; p1=vw.p(v1,T)
def shock(M,v2):
    rr=[r for r in hugoniot_roots(vw,v1,T,M,v2) if r['admissible']]
    return rr[0] if len(rr)==1 else None
def fan(M,v3): return fan_state(vw,v1,T,M,v3)
def solve(M1,M4,kind,vR0,vL0):
    def res(x):
        vR,vL=x
        if kind=='shock_fan':
            a=shock(M1,vR); b=fan(M4,vL)
            if a is None or b is None: return np.array([1e3,1e3])
            return np.array([a['p2']-b['p3'], a['theta']-b['theta']])
        if kind=='fan_shock':
            a=fan(M1,vR); b=shock(M4,vL)
            if a is None or b is None: return np.array([1e3,1e3])
            return np.array([a['p3']-b['p2'], a['theta']-b['theta']])
        a=fan(M1,vR); b=fan(M4,vL)
        if a is None or b is None: return np.array([1e3,1e3])
        return np.array([a['p3']-b['p3'], a['theta']-b['theta']])
    return least_squares(res,[vR0,vL0],bounds=([v1*0.95]*2,[v1*1.8]*2),xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=300)
if __name__=='__main__':
    cases=[(1.7,0.2,[('shock_fan',1.4116,1.4116),('fan_shock',1.3304,1.3305),('fan_fan',1.3507,1.3507)]),
           (1.5,0.05,[('shock_fan',1.1182,1.1183),('fan_shock',1.1037,1.10366),('fan_fan',1.10853,1.10853)])]
    for M,s,items in cases:
        M1,M4=M-s,M+s; print('===',M,s)
        for kind,vR0,vL0 in items:
            sol=solve(M1,M4,kind,v1*vR0,v1*vL0)
            a=shock(M1,sol.x[0]) if kind=='shock_fan' else fan(M1,sol.x[0])
            b=fan(M4,sol.x[1]) if kind=='shock_fan' else (shock(M4,sol.x[1]) if kind=='fan_shock' else fan(M4,sol.x[1]))
            p=a['p2'] if 'p2' in a else a['p3']; th=a['theta']
            print(kind,'vR',round(sol.x[0]/v1,5),'vL',round(sol.x[1]/v1,5),'cost',sol.cost,'p/p1',round(p/p1,6),'theta',round(th,6))
