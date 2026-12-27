#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code"); sys.path.append("../../w3/code"); sys.path.append(".")
from scipy.optimize import least_squares
from eos_models import VdW
from general_waves import hugoniot_roots, fan_state
from find_w4b_compound import turning_point, left_compound_curve, right_shock_curve
from find_w4b_intersections import seg_intersections
from validate_w4b_compound import left_state, right_state, M, s, tp
from find_w4b_compound import vw, v1, T, p1

def solve_compound(s):
    M=1.5; tp=turning_point(M+s)
    if tp is None: return None
    L=left_compound_curve(M+s)[1]; R=right_shock_curve(M-s)
    if L is None or len(L)<2 or len(R)<2: return None
    hits=seg_intersections(L[:, [0,1,2]], R[:, [0,1,2]])
    out=[]
    for h in hits:
        vL0,vR0=h[2],h[3]
        def ls(vL):
            rr=[r for r in hugoniot_roots(vw,tp['v'],tp['T'],tp['M'],vL) if r['admissible']]
            return rr[0] if len(rr)==1 else None
        def rs(vR):
            rr=[r for r in hugoniot_roots(vw,v1,T,M-s,vR) if r['admissible']]
            return rr[0] if len(rr)==1 else None
        def res(x):
            a=ls(x[0]); b=rs(x[1])
            if a is None or b is None: return np.array([1e3,1e3])
            return np.array([a['p2']-b['p2'], (tp['theta']+a['theta'])-b['theta']])
        sol=least_squares(res,[vL0,vR0],bounds=([tp['v']*0.6]*2,[tp['v']*0.99]*2),xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=200)
        a=ls(sol.x[0]); b=rs(sol.x[1])
        if a is None or b is None or sol.cost>1e-10: continue
        at=vw.a(tp['v'],tp['T']); a1=vw.a(v1,T)
        laxL = a['un1']>at and a['un2']<vw.a(a['v2'],a['T2'])
        laxR = b['un1']>a1 and b['un2']<vw.a(b['v2'],b['T2'])
        out.append((M,s,sol.x[0]/v1,sol.x[1]/v1,tp['v']/v1,a['p2']/p1,tp['theta']+a['theta'],sol.cost,laxL,laxR))
    return out

if __name__=='__main__':
    for s in [0.05,0.1,0.15,0.2,0.25,0.28]:
        out=solve_compound(s)
        if not out: print('s',s,'no compound'); continue
        for r in out: print('s',s,'vL',round(r[2],5),'vR',round(r[3],5),'v*',round(r[4],5),'p/p1',round(r[5],6),'th',round(r[6],6),'cost',f'{r[7]:.2e}','lax',r[8],r[9])
