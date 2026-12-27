#!/usr/bin/env python3
import sys, numpy as np
sys.path.append("../../w2/general_eos/code"); sys.path.append("../../w3/code"); sys.path.append(".")
from eos_models import CoolPropEOS
from general_waves import hugoniot_roots, fan_state
from find_w4b_intersections import seg_intersections
from scipy.optimize import least_squares

def make_eos(fluid):
    eos=CoolPropEOS(fluid)
    eos.T_from_sv=lambda s,v,eos=eos: eos.PropsSI("T","D",1.0/v,"S",s,eos.fluid)
    return eos

def shock_rows(eos,v1,T,M,n=120):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        rr=[r for r in hugoniot_roots(eos,v1,T,M,v) if r["admissible"]]
        if len(rr)==1:
            r=rr[0]; rows.append((v,r["p2"],r["theta"]))
    return np.array(rows) if rows else np.empty((0,3))

def fan_rows(eos,v1,T,M,n=160):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        r=fan_state(eos,v1,T,M,v,n=101)
        if r is not None and r["PM_min"]*r["PM_max"]>0:
            rows.append((v,r["p3"],r["theta"]))
    return np.array(rows) if rows else np.empty((0,3))

def run(fluid,T,rho,M,s):
    eos=make_eos(fluid); v1=1.0/rho; p1=eos.p(v1,T)
    M1,M4=M-s,M+s
    scR=shock_rows(eos,v1,T,M1); fcR=fan_rows(eos,v1,T,M1)
    scL=shock_rows(eos,v1,T,M4); fcL=fan_rows(eos,v1,T,M4)
    print(fluid,'M',M,'s',s,'rows',len(scR),len(fcR),len(scL),len(fcL), flush=True)
    for rn,A in [('shock',scR),('fan',fcR)]:
        for ln,B in [('shock',scL),('fan',fcL)]:
            if len(A)<2 or len(B)<2: continue
            hits=seg_intersections(A,B)
            if hits:
                print(f' {rn}+{ln}: {len(hits)} hits')
                for h in hits[:5]: print(f'   th={h[0]:.6f} p/p1={h[1]/p1:.6f} vR={h[2]/v1:.5f} vL={h[3]/v1:.5f}')

if __name__=='__main__':
    for fluid,T,rho in [('D6',639.62,166.19),('D5',610.2620916152106,157.14204167296293)]:
        run(fluid,T,rho,1.5,0.2)
