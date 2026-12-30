#!/usr/bin/env python3
"""Vectorized CoolProp shock/fan tools for the real-fluid compound work."""
import sys, numpy as np
from pathlib import Path
ROOT=Path('/home/user/AImodel/DS/ChatLog/ideas/NICFD/KHI/inviscid_nonli/routeA_scoping')
sys.path.append(str(ROOT/'paper-jfm/data-and-code/w2/general_eos/code'))
sys.path.append(str(ROOT/'paper-jfm/data-and-code/w4b/code'))
from scipy.optimize import brentq
from eos_models import CoolPropEOS
from general_waves import _p_grid, fan_state
from CoolProp.CoolProp import PropsSI

class E(CoolPropEOS):
    def T_from_sv(self,s,v): return PropsSI('T','S',s,'D',1/v,self.fluid)

def _hugoniot_F_scalar(eos,v1,p1,h1,v2,p):
    try:
        T2=eos.T_from_pv(p,v2)
        if not np.isfinite(T2) or T2<=0: return np.nan
        return eos.h(v2,T2)-h1-0.5*(p-p1)*(v1+v2)
    except Exception:
        return np.nan

def hugoniot_roots_fast(eos,v1,T1,M1,v2):
    """Same roots as general_waves.hugoniot_roots, but vectorized over p."""
    if v2<=0: return []
    if hasattr(eos,'b') and v2 <= eos.b*1.000001: return []
    p1=eos.p(v1,T1); h1=eos.h(v1,T1); s1=eos.s(v1,T1); a1=eos.a(v1,T1)
    V1=M1*a1
    compression=v2<v1
    ps=_p_grid(p1,compression)
    try:
        T2s=PropsSI('T','P',ps,'D',1.0/v2,eos.fluid)
        h2s=PropsSI('H','P',ps,'D',1.0/v2,eos.fluid)
    except Exception:
        return []
    F=h2s-h1-0.5*(ps-p1)*(v1+v2)
    roots=[]
    for i in range(len(ps)-1):
        fi,fj=F[i],F[i+1]
        if not (np.isfinite(fi) and np.isfinite(fj)): continue
        if fi==0: roots.append(float(ps[i])); continue
        if fj==0 or fi*fj<0:
            try:
                roots.append(float(brentq(lambda p: _hugoniot_F_scalar(eos,v1,p1,h1,v2,p),ps[i],ps[i+1],xtol=1e-13)))
            except ValueError:
                pass
    out=[]
    for p2 in np.unique(np.round(roots,14)):
        if p2<=0: continue
        try:
            T2=eos.T_from_pv(p2,v2)
            if not np.isfinite(T2) or T2<=0: continue
            s2=eos.s(v2,T2); j2=(p2-p1)/(v1-v2)
            if j2<=0: continue
            j=np.sqrt(j2); un1,un2=j*v1,j*v2
            if un1>=V1: continue
            ut2=V1*V1-un1*un1
            if ut2<=0: continue
            ut=np.sqrt(ut2)
            theta=np.arctan2(ut*(un1-un2),ut*ut+un1*un2)
            out.append(dict(v2=v2,p2=p2,T2=T2,s2=s2,ds=s2-s1,
                            admissible=(s2>s1),theta=theta,j=j,
                            un1=un1,un2=un2,ut=ut))
        except Exception:
            continue
    return out

def turning_point_fast(eos,v1,T,M,n=220):
    s1=eos.s(v1,T); h1=eos.h(v1,T); a1=eos.a(v1,T)
    H=h1+0.5*(M*a1)**2
    vs=np.linspace(0.35*v1,0.999*v1,n)
    try:
        Ts=PropsSI('T','S',s1,'D',1.0/vs,eos.fluid)
        ps=PropsSI('P','S',s1,'D',1.0/vs,eos.fluid)
        hs=PropsSI('H','S',s1,'D',1.0/vs,eos.fluid)
        aa=PropsSI('A','S',s1,'D',1.0/vs,eos.fluid)
        gs=PropsSI('fundamental_derivative_of_gas_dynamics','S',s1,'D',1.0/vs,eos.fluid)
        phases=PropsSI('Phase','S',s1,'D',1.0/vs,eos.fluid)
    except Exception:
        return None
    arg=2*(H-hs)
    mask=np.isfinite(arg)&(arg>0)&np.isfinite(aa)&(aa>0)
    pm=np.full_like(vs,np.nan)
    Mm=np.full_like(vs,np.nan)
    Mm[mask]=np.sqrt(arg[mask])/aa[mask]
    pm[mask]=1+Mm[mask]*(gs[mask]-1)
    # ignore two-phase samples for the root search
    pm[phases==6]=np.nan
    roots=[]
    for i in range(len(vs)-1):
        if np.isfinite(pm[i]) and np.isfinite(pm[i+1]) and pm[i]*pm[i+1]<0:
            roots.append(vs[i])
    if not roots: return None
    v=max(roots)
    # refine the PM root using scalar fan state values
    # (a simple bisection on the same function)
    def pm_at(vv):
        Tt=eos.T_from_sv(s1,vv); ph=eos.phase(vv,Tt)
        if int(ph)==6: return np.nan
        p=eos.p(vv,Tt); h=eos.h(vv,Tt); a=eos.a(vv,Tt); g=eos.gamma(vv,Tt)
        arg2=2*(H-h)
        if arg2<=0: return np.nan
        return 1+(np.sqrt(arg2)/a)*(g-1)
    lo,hi=None,None
    # locate the bracket around v
    for i in range(len(vs)-1):
        if np.isfinite(pm[i]) and np.isfinite(pm[i+1]) and pm[i]*pm[i+1]<0:
            lo,hi=vs[i],vs[i+1]; break
    if lo is not None:
        try:
            v=brentq(pm_at,lo,hi,xtol=1e-14)
        except ValueError:
            pass
    Tt=eos.T_from_sv(s1,v); ph=eos.phase(v,Tt); p=eos.p(v,Tt)
    a=eos.a(v,Tt); g=eos.gamma(v,Tt); h=eos.h(v,Tt)
    Mm=np.sqrt(2*(H-h))/a
    fs=fan_state(eos,v1,T,M,v)
    if fs is None: return None
    return dict(v=v,T=Tt,p=p,M=Mm,Gamma=g,phase=ph,theta=fs['theta'],
                PM_min=fs['PM_min'],PM_max=fs['PM_max'])

def left_curve_fast(eos,v1,T,M,n=100):
    tp=turning_point_fast(eos,v1,T,M)
    if tp is None: return None,None
    rows=[]
    for v2 in np.linspace(tp['v']*0.55,tp['v']*0.999,n):
        try:
            rr=[r for r in hugoniot_roots_fast(eos,tp['v'],tp['T'],tp['M'],v2) if r['admissible']]
        except Exception:
            continue
        if len(rr)!=1: continue
        r=rr[0]
        if v2>=tp['v']: continue
        rows.append((v2,r['p2'],tp['theta']+r['theta'],0))
    return tp,(np.array(rows) if rows else None)

def right_curve_fast(eos,v1,T,M,n=140):
    rows=[]
    for v2 in np.linspace(v1*0.55,v1*1.1,n):
        try:
            rr=[r for r in hugoniot_roots_fast(eos,v1,T,M,v2) if r['admissible']]
        except Exception:
            continue
        if len(rr)!=1: continue
        r=rr[0]
        rows.append((v2,r['p2'],r['theta'],0))
    return (np.array(rows) if rows else None)

if __name__=='__main__':
    import time
    eos=E('D6'); v1=1/641.3993929793198 # wrong rho intentionally replaced below
    # quick benchmark
    T=641.3993929793198; rho=170.44724504671282; v1=1/rho
    t=time.time();
    for v2 in np.linspace(0.56*v1,0.99*v1,20):
        rr=hugoniot_roots_fast(eos,v1,T,1.22,v2)
    print('20 roots time',time.time()-t)
    t=time.time(); tp=turning_point_fast(eos,v1,T,1.78); print('tp time',time.time()-t,tp)
