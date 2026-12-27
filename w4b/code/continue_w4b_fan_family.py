#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code"); sys.path.append("../../w3/code"); sys.path.append(".")
from validate_w4b_fan_2d_wide import solve, shock, fan, v1, p1
from general_waves import hugoniot_roots
from eos_models import VdW
vw=VdW(cv=50.0); T=1.01*vw.Tc

def shock_lax(M,v2):
    rr=[r for r in hugoniot_roots(vw,v1,T,M,v2) if r['admissible']]
    if len(rr)!=1: return None
    r=rr[0]; a1=vw.a(v1,T); a2=vw.a(r['v2'],r['T2'])
    return r['un1']>a1 and r['un2']<a2

def eval_root(kind,M,s,vR,vL):
    sol=solve(M-s,M+s,kind,v1*vR,v1*vL)
    xR,xL=sol.x
    a=shock(M-s,xR) if kind=='shock_fan' else fan(M-s,xR)
    b=fan(M+s,xL) if kind=='shock_fan' else (shock(M+s,xL) if kind=='fan_shock' else fan(M+s,xL))
    if a is None or b is None: return None
    p=a['p2'] if 'p2' in a else a['p3']; th=a['theta']
    fans=[]
    if kind in ('shock_fan','fan_fan'): fans.append(fan(M-s,xR))
    if kind in ('fan_shock','fan_fan'): fans.append(fan(M+s,xL))
    if any(f is None or f['PM_min']*f['PM_max']<=0 or f['M3']<=1 for f in fans): return None
    lax=True
    if kind in ('shock_fan','fan_shock'):
        Ms=M-s if kind=='shock_fan' else M+s
        v2=xR if kind=='shock_fan' else xL
        lax=shock_lax(Ms,v2)
    return dict(M=M,s=s,kind=kind,vR=xR/v1,vL=xL/v1,p=p/p1,theta=th,cost=sol.cost,lax=lax)

if __name__=='__main__':
    M=1.5; rows=[]
    starts={'shock_fan':(1.06527,1.06527),'fan_shock':(1.06282,1.06282),'fan_fan':(1.06343,1.06343)}
    for kind,(vR0,vL0) in starts.items():
        for direction in [-1,1]:
            s=0.2; vR,vL=vR0,vL0; step=0.01
            while True:
                s2=round(s+direction*step,5)
                if s2<0.01 or s2>0.30: break
                r=eval_root(kind,M,s2,vR,vL)
                if r is None:
                    # try half step
                    s2=round(s+direction*step*0.5,5)
                    r=eval_root(kind,M,s2,vR,vL)
                    if r is None: break
                    step*=0.5
                rows.append(r); print(f"{kind} M={M} s={s2}: vR={r['vR']:.5f} vL={r['vL']:.5f} p/p1={r['p']:.6f} th={r['theta']:.6f} cost={r['cost']:.2e} lax={r['lax']}", flush=True)
                s=s2; vR=r['vR']; vL=r['vL']
    np.savetxt("../figures/W4b_fan_family_continuation.csv", np.array(rows,dtype=object), delimiter=",",
               header="M,s,kind,vR_over_v1,vL_over_v1,p_over_p1,theta,cost,lax", comments="", fmt="%s")
    print("saved",len(rows))
