#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code"); sys.path.append("../../w3/code"); sys.path.append(".")
from scipy.optimize import least_squares
from eos_models import CoolPropEOS
from general_waves import hugoniot_roots, fan_state

def make_eos(fluid):
    eos=CoolPropEOS(fluid)
    eos.T_from_sv=lambda s,v,eos=eos: eos.PropsSI("T","D",1.0/v,"S",s,eos.fluid)
    return eos

def shock(eos,v1,T,M,v2):
    rr=[r for r in hugoniot_roots(eos,v1,T,M,v2) if r['admissible']]
    return rr[0] if len(rr)==1 else None
def fan(eos,v1,T,M,v3):
    return fan_state(eos,v1,T,M,v3,n=101)

def validate(fluid,T,rho,M,s,kind,vR0,vL0):
    eos=make_eos(fluid); v1=1.0/rho; p1=eos.p(v1,T); M1,M4=M-s,M+s
    def states(x):
        vR,vL=x
        if kind=='shock_fan':
            a=shock(eos,v1,T,M1,vR); b=fan(eos,v1,T,M4,vL)
        elif kind=='fan_shock':
            a=fan(eos,v1,T,M1,vR); b=shock(eos,v1,T,M4,vL)
        else:
            a=fan(eos,v1,T,M1,vR); b=fan(eos,v1,T,M4,vL)
        return a,b
    def res(x):
        a,b=states(x)
        if a is None or b is None: return np.array([1e3,1e3])
        pa=a['p2'] if 'p2' in a else a['p3']; pb=b['p2'] if 'p2' in b else b['p3']
        return np.array([pa-pb,a['theta']-b['theta']])
    sol=least_squares(res,[v1*vR0,v1*vL0],bounds=([v1*1.001]*2,[v1*1.16]*2),xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=300)
    a,b=states(sol.x)
    if a is None or b is None: return None
    pa=a['p2'] if 'p2' in a else a['p3']
    # fan PM
    fans=[]
    if kind in ('shock_fan','fan_fan'): fans.append(fan(eos,v1,T,M4,sol.x[1]))
    if kind in ('fan_shock','fan_fan'): fans.append(fan(eos,v1,T,M1,sol.x[0]))
    pms=[(f['PM_min'],f['PM_max'],f['M3']) for f in fans if f is not None]
    # shock Lax
    lax=True; sdata=None
    if kind in ('shock_fan','fan_shock'):
        Ms=M1 if kind=='shock_fan' else M4; v2=sol.x[0] if kind=='shock_fan' else sol.x[1]
        r=shock(eos,v1,T,Ms,v2)
        if r is None: lax=False
        else:
            a1=eos.a(v1,T); a2=eos.a(r['v2'],r['T2'])
            lax=(r['un1']>a1 and r['un2']<a2); sdata=(r['un1']/a1,r['un2']/a2,r['ds'])
    phaseR=eos.phase(a['v2'] if 'v2' in a else a['v3'], a['T2'] if 'v2' in a else a['T3'])
    phaseL=eos.phase(b['v2'] if 'v2' in b else b['v3'], b['T2'] if 'v2' in b else b['T3'])
    return dict(vR=sol.x[0]/v1,vL=sol.x[1]/v1,p=pa/p1,theta=a['theta'],cost=sol.cost,lax=lax,sdata=sdata,pms=pms,phaseR=phaseR,phaseL=phaseL)

if __name__=='__main__':
    cases=[
      ('D6',639.62,166.19,[('shock_fan',1.10005),('fan_shock',1.09771),('fan_fan',1.09832)]),
      ('D5',610.2620916152106,157.14204167296293,[('shock_fan',1.12539),('fan_shock',1.12429),('fan_fan',1.12458)])
    ]
    for fluid,T,rho,ks in cases:
        print('===',fluid)
        for kind,v0 in ks:
            try:
                r=validate(fluid,T,rho,1.5,0.2,kind,v0,v0)
                print(kind,r)
            except Exception as e: print(kind,'error',e)
