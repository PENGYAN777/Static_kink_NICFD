#!/usr/bin/env python3
import sys, numpy as np, csv
sys.path.append('../compound/code'); sys.path.append('code')
from fast_waves import E, hugoniot_roots_fast
from general_waves import fan_state
from find_w4b_intersections import seg_intersections
from scipy.optimize import least_squares
T=610.2620916152106; RHO=157.14204167296293; M=1.5; eos=E('D5'); v1=1/RHO

def root(Mx,v):
    try: rr=[r for r in hugoniot_roots_fast(eos,v1,T,Mx,v) if r['admissible']]
    except Exception: return None
    return rr[0] if len(rr)==1 else None

def shock_rows(Mx,n=140):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        try: rr=[r for r in hugoniot_roots_fast(eos,v1,T,Mx,v) if r['admissible']]
        except Exception: continue
        if len(rr)==1: rows.append((v,rr[0]['p2'],rr[0]['theta']))
    return np.array(rows) if rows else np.empty((0,3))

def fan_rows(Mx,n=160):
    rows=[]
    for v in np.linspace(v1*1.001,v1*1.16,n):
        r=fan_state(eos,v1,T,Mx,v,n=101)
        if r is not None and r['PM_min']*r['PM_max']>0: rows.append((v,r['p3'],r['theta']))
    return np.array(rows) if rows else np.empty((0,3))

def contact_from_kind(rn,ln,M,s,vR,vL):
    if rn=='shock':
        r=root(M-s,vR); Vr=np.hypot(r['un2'],r['ut']); rho_r=1/r['v2']; cr=eos.a(r['v2'],r['T2'])
    else:
        r=fan_state(eos,v1,T,M-s,vR,n=201); Vr=r['V3']; rho_r=1/vR; cr=eos.a(vR,r['T3'])
    if ln=='shock':
        l=root(M+s,vL); Vl=np.hypot(l['un2'],l['ut']); rho_l=1/l['v2']; cl=eos.a(l['v2'],l['T2'])
    else:
        l=fan_state(eos,v1,T,M+s,vL,n=201); Vl=l['V3']; rho_l=1/vL; cl=eos.a(vL,l['T3'])
    return Vr,Vl,rho_r,rho_l,cr,cl

rows=[]
for s in [0.18,0.20,0.22,0.24,0.26,0.28]:
    # both shock
    def res(x):
        a=root(M-s,x[0]); b=root(M+s,x[1])
        if a is None or b is None: return np.array([1e3,1e3])
        return np.array([a['p2']-b['p2'],a['theta']-b['theta']])
    sol=least_squares(res,[1.08*v1,1.08*v1],xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=200)
    a=root(M-s,sol.x[0]); b=root(M+s,sol.x[1])
    if a is not None and b is not None:
        V2=np.hypot(a['un2'],a['ut']); V3=np.hypot(b['un2'],b['ut']); c=eos.a(a['v2'],a['T2']); mc=(V2+V3)/(2*c)
        rows.append(('both-rarefaction',s,float(mc),float(V2),float(V3),float(c)))
        print('both',s,mc)
    # fan family
    scR=shock_rows(M-s); fcR=fan_rows(M-s); scL=shock_rows(M+s); fcL=fan_rows(M+s)
    for rn,A in [('shock',scR),('fan',fcR)]:
        for ln,B in [('shock',scL),('fan',fcL)]:
            if len(A)<2 or len(B)<2: continue
            hits=seg_intersections(A,B)
            if not hits: continue
            h=hits[0]; Vr,Vl,rho_r,rho_l,cr,cl=contact_from_kind(rn,ln,M,s,h[2],h[3])
            mc=(Vr+Vl)/(2*((cr+cl)/2))
            rows.append((rn+'+'+ln,s,float(mc),float(Vr),float(Vl),float((cr+cl)/2)))
            print(rn+'+'+ln,s,mc)
with open('data/d5_phase_M1.5.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['kind','s','Mcontact','Vr','Vl','c']); w.writerows(rows)
