#!/usr/bin/env python3
import sys, numpy as np
from pathlib import Path
ROOT=Path('/home/user/AImodel/DS/ChatLog/ideas/NICFD/KHI/inviscid_nonli/routeA_scoping')
sys.path.append(str(ROOT/'paper-jfm/data-and-code/w2/general_eos/code'))
sys.path.append(str(ROOT/'paper-jfm/data-and-code/w4b/code'))
from scipy.optimize import least_squares
from eos_models import CoolPropEOS
from general_waves import hugoniot_roots, fan_state
from find_w4b_intersections import seg_intersections
from CoolProp.CoolProp import PropsSI

class E(CoolPropEOS):
    def T_from_sv(self,s,v): return PropsSI('T','S',s,'D',1/v,self.fluid)

def turning_point(eos,v1,T,M,n=220):
    s1=eos.s(v1,T); h1=eos.h(v1,T); a1=eos.a(v1,T)
    H=h1+0.5*(M*a1)**2
    vs=np.linspace(0.35*v1,0.999*v1,n)
    rows=[]
    for v in vs:
        try:
            Tt=eos.T_from_sv(s1,v); ph=eos.phase(v,Tt)
            if int(ph)==6: continue
            p=eos.p(v,Tt); h=eos.h(v,Tt); a=eos.a(v,Tt); g=eos.gamma(v,Tt)
            arg=2*(H-h)
            if arg<=0: continue
            Mm=np.sqrt(arg)/a; pm=1+Mm*(g-1)
            rows.append((v,pm,Tt,p,Mm,ph))
        except Exception:
            pass
    rows=sorted(rows)
    roots=[]
    for i in range(len(rows)-1):
        if rows[i][1]*rows[i+1][1]<0:
            roots.append(rows[i][0])
    if not roots: return None
    v=max(roots)
    # recompute tp
    Tt=eos.T_from_sv(s1,v); ph=eos.phase(v,Tt); p=eos.p(v,Tt); a=eos.a(v,Tt); g=eos.gamma(v,Tt); h=eos.h(v,Tt); Mm=np.sqrt(2*(H-h))/a
    fs=fan_state(eos,v1,T,M,v)
    if fs is None: return None
    return dict(v=v,T=Tt,p=p,M=Mm,Gamma=g,phase=ph,theta=fs['theta'],PM_min=fs['PM_min'],PM_max=fs['PM_max'])

def left_curve(eos,v1,T,M,n=100):
    tp=turning_point(eos,v1,T,M)
    if tp is None: return None,None
    rows=[]
    for v2 in np.linspace(tp['v']*0.55,tp['v']*0.999,n):
        try:
            rr=[r for r in hugoniot_roots(eos,tp['v'],tp['T'],tp['M'],v2) if r['admissible']]
        except Exception:
            continue
        if len(rr)!=1: continue
        r=rr[0]
        if v2>=tp['v']: continue
        rows.append((v2,r['p2'],tp['theta']+r['theta'],0))
    return tp,np.array(rows) if rows else None

def right_curve(eos,v1,T,M,n=140):
    rows=[]
    for v2 in np.linspace(v1*0.55,v1*1.1,n):
        try:
            rr=[r for r in hugoniot_roots(eos,v1,T,M,v2) if r['admissible']]
        except Exception:
            continue
        if len(rr)!=1: continue
        r=rr[0]
        rows.append((v2,r['p2'],r['theta'],0))
    return np.array(rows) if rows else None

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('fluid'); ap.add_argument('--T',type=float,required=True); ap.add_argument('--rho',type=float,required=True)
    ap.add_argument('--M',type=float,default=1.5); ap.add_argument('--s',type=float,default=0.2)
    a=ap.parse_args(); eos=E(a.fluid); v1=1/a.rho; p1=eos.p(v1,a.T)
    print('upstream phase',eos.phase(v1,a.T),'Gamma',eos.gamma(v1,a.T),'p',p1)
    tp,L=left_curve(eos,v1,a.T,a.M+a.s); R=right_curve(eos,v1,a.T,a.M-a.s)
    print('tp',tp)
    print('L,R',None if L is None else len(L),None if R is None else len(R))
    if L is not None and R is not None and len(L)>1 and len(R)>1:
        hits=seg_intersections(L[:, [0,1,2]], R[:, [0,1,2]])
        print('hits',len(hits))
        for h in hits[:10]: print('hit theta,p/v1',h[0],h[1]/p1,h[2]/v1,h[3]/v1)
